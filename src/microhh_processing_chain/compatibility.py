"""Check a MicroHH ``.ini`` file against the MicroHH version of an executable.

MicroHH ignores ``.ini`` items it does not read (it only prints
``[group][item] is not used!`` at the end of the initialisation) and aborts on
switch values it does not know. Which items and values are valid depends on
the MicroHH version, so they are taken from the MicroHH source code at the
commit the executable was built from:

1. :func:`read_executable_version` reads the ``git describe`` string that
   MicroHH compiles into the executable.
2. :func:`read_ini_schema` reads the items and switch values from the calls of
   ``Input::get_item`` and ``Input::get_list`` in the source code of that
   version.
3. :func:`find_ini_problems` compares a namelist with them.
"""

import io
import logging
import re
import subprocess
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from microhh_processing_chain.namelist import Namelist, NamelistValue

logger = logging.getLogger(__name__)

# Written by main/microhh.cxx as "Microhh git-hash: " GITHASH "\n", with GITHASH
# the output of "git describe --dirty --tags" at configure time.
_VERSION_PATTERN = re.compile(rb"Microhh git-hash: ([ -~]+)")
_VERSION_NOT_AVAILABLE = "not available"
_DIRTY_SUFFIX = "-dirty"
# The version is read from a binary file and passed to git as a revision.
_REVISION_PATTERN = re.compile(r"[0-9A-Za-z][0-9A-Za-z._/-]*")

_SOURCE_FOLDER = "src"
_INPUT_SOURCE_FILE = "input.cxx"
_SOURCE_SUFFIXES = (".cxx", ".cu", ".h")

_STRING_LITERAL = r'"(?:\\.|[^"\\\n])*"'
_CHAR_LITERAL = r"'(?:\\.|[^'\\\n])'"
_TOKEN_PATTERN = re.compile(
    rf"{_STRING_LITERAL}|{_CHAR_LITERAL}|//[^\n]*|/\*.*?\*/", re.DOTALL
)
_STRING_PATTERN = re.compile(_STRING_LITERAL)
_ARGUMENT = rf'{_STRING_LITERAL}|[^,;"]+?'
# get_item<T>(group, item, ...) and get_list<T>(group, item, ...).
_CALL_PATTERN = re.compile(
    r"get_(?:item|list)\s*<\s*([^<>;()]+?)\s*>\s*\(\s*"
    rf"({_ARGUMENT})\s*,\s*({_ARGUMENT})\s*[,)]"
)
# variable = input.get_item<std::string>("group", "item", ...).
_SWITCH_PATTERN = re.compile(
    r"(\w+)\s*=\s*[\w.>-]*?get_item\s*<\s*std::string\s*>\s*\(\s*"
    rf"({_STRING_LITERAL})\s*,\s*({_STRING_LITERAL})"
)
_STRING_TYPE = "std::string"
_BOOL_TYPE = "bool"
# Input_tools::get_item_from_stream<bool> accepts these after lowercasing.
_BOOL_VALUES = frozenset({"0", "1", "true", "false"})
# A string item compared with a single literal is more likely a free-form
# value with one special case than a switch.
_MIN_SWITCH_VALUES = 2


@dataclass(frozen=True)
class IniSchema:
    """The ``.ini`` items read by one MicroHH version.

    Attributes:
        version: ``git describe`` string of the executable, or None if the
            executable holds none.
        source: Description of where the source code was read from.
        exact: Whether the source code is exactly the one the executable was
            built from. False for executables built with uncommitted changes
            and whenever the commit of the executable could not be read.
        items: Item names read per group.
        dynamic_items: Further accepted names per group, for groups in which
            MicroHH reads an item through a variable name. These are all
            string literals of the source files doing so.
        types: C++ types an item is read as, by ``(group, item)``.
        switch_values: Values a string switch is compared with, by
            ``(group, item)``.
    """

    version: Optional[str]
    source: str
    exact: bool
    items: dict[str, frozenset[str]]
    dynamic_items: dict[str, frozenset[str]]
    types: dict[tuple[str, str], frozenset[str]]
    switch_values: dict[tuple[str, str], frozenset[str]]


def read_executable_version(executable: Union[str, Path]) -> Optional[str]:
    """Read the ``git describe`` string compiled into a MicroHH executable.

    Args:
        executable: Path to the MicroHH executable.

    Returns:
        The version, for example ``2.0.2-609-gc31b5074`` or
        ``2.0.2-611-gc5cbdea5-dirty``, or None if the executable holds none.
    """
    match = _VERSION_PATTERN.search(Path(executable).read_bytes())
    if match is None:
        return None

    version = match.group(1).decode("ascii").strip()
    if version == _VERSION_NOT_AVAILABLE or version == "":
        return None
    return version


def is_source_directory(directory: Union[str, Path]) -> bool:
    """Return whether a directory is the root of a MicroHH source tree."""
    return Path(directory, _SOURCE_FOLDER, _INPUT_SOURCE_FILE).is_file()


def find_source_directory(executable: Union[str, Path]) -> Optional[Path]:
    """Find the MicroHH source tree an executable was built in.

    Args:
        executable: Path to the MicroHH executable, usually in a build folder
            inside the MicroHH repository.

    Returns:
        The closest parent directory that is a MicroHH source tree, or None.
    """
    for parent in Path(executable).resolve().parents:
        if is_source_directory(parent):
            return parent
    return None


def _run_git(source_directory: Path, *arguments: str) -> Optional[bytes]:
    """Return the output of a git command, or None if it fails."""
    try:
        result = subprocess.run(
            ["git", "-C", str(source_directory), *arguments],
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def _resolve_commit(source_directory: Path, revision: str) -> Optional[str]:
    """Return the commit hash of a revision, or None if it is unknown."""
    if _REVISION_PATTERN.fullmatch(revision) is None:
        return None
    output = _run_git(
        source_directory, "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}"
    )
    if output is None:
        return None
    return output.decode("ascii").strip()


def _read_working_tree(source_directory: Path) -> dict[str, str]:
    """Read the MicroHH source files of the working tree, by file path."""
    files = {}
    for path in sorted(Path(source_directory, _SOURCE_FOLDER).rglob("*")):
        if path.suffix in _SOURCE_SUFFIXES and path.is_file():
            files[str(path.relative_to(source_directory))] = path.read_text(
                encoding="utf-8", errors="replace"
            )
    return files


def _read_commit(source_directory: Path, commit: str) -> Optional[dict[str, str]]:
    """Read the MicroHH source files of a commit, by file path.

    The files are read from the git repository, so neither the checked-out
    branch nor uncommitted changes matter.
    """
    archive = _run_git(source_directory, "archive", "--format=tar", commit, "src")
    if archive is None:
        return None

    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.endswith(_SOURCE_SUFFIXES):
                continue
            content = tar.extractfile(member)
            if content is not None:
                files[member.name] = content.read().decode("utf-8", errors="replace")
    return files


def _read_source_files(
    source_directory: Path, version: Optional[str]
) -> tuple[dict[str, str], str, bool]:
    """Read the source files that match an executable version best.

    Returns:
        The source files by path, a description of where they were read from
        and whether they are exactly the source of the executable.
    """
    working_tree = f"working tree of {source_directory}"

    if version is None:
        logger.warning(
            "The MicroHH executable holds no git version. Using the %s, which "
            "may differ from the source of the executable.",
            working_tree,
        )
        return _read_working_tree(source_directory), working_tree, False

    revision = version.removesuffix(_DIRTY_SUFFIX)
    commit = _resolve_commit(source_directory, revision)
    files = None if commit is None else _read_commit(source_directory, commit)
    if commit is None or files is None:
        logger.warning(
            "Cannot read MicroHH %s from a git repository at %s. Using the "
            "working tree, which may differ from the source of the executable.",
            version,
            source_directory,
        )
        return _read_working_tree(source_directory), working_tree, False

    if not version.endswith(_DIRTY_SUFFIX):
        return files, f"commit {commit[:10]} of {source_directory}", True

    # The uncommitted changes of the build are unknown. They are most likely
    # still in the working tree if it is at the same commit.
    if commit == _resolve_commit(source_directory, "HEAD"):
        return _read_working_tree(source_directory), working_tree, False
    return (
        files,
        f"commit {commit[:10]} of {source_directory} without the uncommitted "
        "changes of the build",
        False,
    )


def _strip_comments(text: str) -> str:
    """Remove C++ comments, keeping string and character literals."""

    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return " " if token.startswith("/") else token

    return _TOKEN_PATTERN.sub(replace, text)


def _unquote(literal: str) -> str:
    """Return the content of a C++ string literal."""
    return literal[1:-1]


def _is_literal(argument: str) -> bool:
    """Return whether a call argument is a string literal."""
    return argument.startswith('"')


def read_ini_schema(
    source_directory: Union[str, Path], version: Optional[str] = None
) -> IniSchema:
    """Read the ``.ini`` items of a MicroHH version from its source code.

    The source files are read from the commit named by `version`. For a
    version ending in ``-dirty`` (built with uncommitted changes), the working
    tree is used if it is at the same commit. The working tree is also used
    if `version` is None or cannot be read from the git repository. Only a
    clean build read from its commit gives an exact schema.

    Items are collected from all ``get_item<T>("group", "item", ...)`` and
    ``get_list<T>("group", "item", ...)`` calls. The supported values of a
    string switch are the string literals its variable is compared with in the
    file that reads it. Switches with fewer than two such values are left out.

    Args:
        source_directory: Root of the MicroHH repository.
        version: ``git describe`` string of the executable, as returned by
            :func:`read_executable_version`.

    Returns:
        The items and switch values read by this MicroHH version.

    Raises:
        FileNotFoundError: If `source_directory` is not a MicroHH source tree.
    """
    source_directory = Path(source_directory)
    if not is_source_directory(source_directory):
        raise FileNotFoundError(
            f"{source_directory} is not a MicroHH source tree: "
            f"{_SOURCE_FOLDER}/{_INPUT_SOURCE_FILE} is missing."
        )

    files, source, exact = _read_source_files(source_directory, version)

    items: defaultdict[str, set[str]] = defaultdict(set)
    dynamic_items: defaultdict[str, set[str]] = defaultdict(set)
    types: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    switch_values: defaultdict[tuple[str, str], set[str]] = defaultdict(set)

    for text in files.values():
        text = _strip_comments(text)

        for item_type, group, item in _CALL_PATTERN.findall(text):
            if not _is_literal(group):
                continue
            if _is_literal(item):
                items[_unquote(group)].add(_unquote(item))
                types[(_unquote(group), _unquote(item))].add(item_type)
            else:
                dynamic_items[_unquote(group)].update(
                    _unquote(literal) for literal in _STRING_PATTERN.findall(text)
                )

        for variable, group, item in _SWITCH_PATTERN.findall(text):
            comparison = re.compile(
                rf"\b{re.escape(variable)}\s*[=!]=\s*({_STRING_LITERAL})"
            )
            switch_values[(_unquote(group), _unquote(item))].update(
                _unquote(literal) for literal in comparison.findall(text)
            )

    return IniSchema(
        version=version,
        source=source,
        exact=exact,
        items={group: frozenset(names) for group, names in items.items()},
        dynamic_items={
            group: frozenset(names) for group, names in dynamic_items.items()
        },
        types={key: frozenset(value) for key, value in types.items()},
        switch_values={
            key: frozenset(values - {""})
            for key, values in switch_values.items()
            if len(values - {""}) >= _MIN_SWITCH_VALUES
        },
    )


def _is_bool(value: NamelistValue) -> bool:
    """Return whether MicroHH reads a namelist value as a bool."""
    return isinstance(value, bool) or str(value).strip().lower() in _BOOL_VALUES


def _format_value(value: NamelistValue) -> str:
    """Format a namelist value as it is written in the .ini file."""
    if isinstance(value, list):
        return ",".join(str(element) for element in value)
    return str(value)


def _find_value_problem(
    group: str, name: str, item: str, value: NamelistValue, schema: IniSchema
) -> Optional[str]:
    """Return the problem of an item value, or None if it is supported."""
    item_types = schema.types.get((group, item), frozenset())

    if item_types == {_BOOL_TYPE}:
        values = value if isinstance(value, list) else [value]
        if not all(_is_bool(element) for element in values):
            return (
                f"[{group}] {name}={_format_value(value)}: "
                "this version reads a true/false switch (0, 1, true or false)"
            )
        return None

    supported = schema.switch_values.get((group, item))
    if (
        supported is None
        or item_types != {_STRING_TYPE}
        or isinstance(value, (list, bool))
    ):
        return None

    if str(value).strip() not in supported:
        return (
            f"[{group}] {name}={_format_value(value)}: unsupported value "
            f"(supported: {', '.join(sorted(supported))})"
        )
    return None


def find_ini_problems(config: Namelist, schema: IniSchema) -> list[str]:
    """Find the items of a namelist a MicroHH version cannot use.

    Reported are groups and items the version does not read, values other
    than ``0``, ``1``, ``true`` or ``false`` for items read as a bool, and
    values of string switches the version does not compare with. An item
    ``item[subitem]`` is checked by its item name.

    Missing items and numeric values are not checked.

    Args:
        config: Namelist of the ``.ini`` file.
        schema: Items of the MicroHH version from :func:`read_ini_schema`.

    Returns:
        One description per problem, empty if there are none.
    """
    problems = []

    for group, group_items in config.groups.items():
        if len(group_items) == 0:
            continue

        known = schema.items.get(group, frozenset())
        dynamic = schema.dynamic_items.get(group, frozenset())
        if len(known) == 0 and len(dynamic) == 0:
            problems.append(f"[{group}]: group not read by this version")
            continue

        for name, value in group_items.items():
            item = name.split("[", 1)[0]
            if item not in known and item not in dynamic:
                problems.append(f"[{group}] {name}: not read by this version")
                continue

            problem = _find_value_problem(group, name, item, value, schema)
            if problem is not None:
                problems.append(problem)

    return problems
