"""Tests for the check of an INI file against a MicroHH version."""

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import cscs
import pytest

import microhh_processing_chain.initialisation as init
from microhh_processing_chain import compatibility
from microhh_processing_chain import preprocessing as pre
from microhh_processing_chain.namelist import Namelist

requires_git = pytest.mark.skipif(
    shutil.which("git") is None, reason="git is not installed"
)

_INPUT_CXX = """
template bool Input::get_item<bool>(
        const std::string&, const std::string&, const std::string&);
template std::string Input::get_item<std::string>(
        const std::string&, const std::string&, const std::string&);
"""

_MODEL_CXX = """
npx = input.get_item<int>("master", "npx", "", 1);
npy = input.get_item<int>("master", "npy", "", 1);
wallclocklimit = input.get_item<double>("master", "wallclocklimit", "", 1.e8);
starttime = input.get_item<double>("time", "starttime", "");
endtime = input.get_item<double>("time", "endtime", "");
sbot[it.first] = input.get_item<TF>("boundary", "sbot", it.first);
"""

_SOURCE_CXX = """
// old = inputin.get_item<bool>("source", "removed", "", false);
Source::Source(Input& inputin)
{
    std::string sw_source = inputin.get_item<std::string>(
            "source", "swsource", "", "0");
    /* blocked = inputin.get_item<int>("source", "blocked", "");
       still blocked */
    if (sw_source == "0")
        return;
    else if (sw_source != "gaussian")
        throw std::runtime_error("Illegal option // not a comment");

    sourcelist = inputin.get_list<std::string>(
            "source",
            "sourcelist", "");
    swvmr = inputin.get_list<bool>("source", "swvmr", "");
    sw_profile = inputin.get_item<bool>("source", "sw_profile", "", false);

    std::string name = inputin.get_item<std::string>("source", "name", "", "");
    if (name == "none")
        return;
}
"""

_LSM_CXX = """
auto init_homogeneous = [&](std::vector<TF>& field, std::string name)
{
    const TF value = input.get_item<TF>("land_surface", name.c_str(), "");
};
init_homogeneous(lai, "lai");
"""

_NEW_ITEM_CXX = 'loadtime = input.get_item<int>("source", "{item}", "");\n'

# Times of an executable whose version was set before it was linked [s since 1970].
_FIRST_COMMIT_TIME = 1_700_000_000
_LINK_TIME = _FIRST_COMMIT_TIME + 1000


def _make_source_tree(tmp_path: Path) -> Path:
    """Create a minimal MicroHH source tree with a build folder."""
    root = tmp_path / "microhh_repository"
    source = root / "src"
    source.mkdir(parents=True)
    (root / "build").mkdir()
    (source / "input.cxx").write_text(_INPUT_CXX)
    (source / "model.cxx").write_text(_MODEL_CXX)
    (source / "source.cxx").write_text(_SOURCE_CXX)
    (source / "boundary_surface_lsm.cxx").write_text(_LSM_CXX)
    return root


def _make_executable(directory: Path, version: Optional[str]) -> Path:
    """Create a file holding the version string of a MicroHH executable."""
    executable = directory / "microhh"
    content = b"\x7fELF\x00"
    if version is not None:
        content += b"Microhh git-hash: " + version.encode() + b"\n\x00"
    executable.write_bytes(content)
    return executable


def _git(root: Path, *arguments: str, time: Optional[int] = None) -> str:
    """Run git in the source tree and return its output."""
    environment = dict(os.environ)
    if time is not None:
        environment["GIT_COMMITTER_DATE"] = f"{time} +0000"
    result = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            *arguments,
        ],
        capture_output=True,
        check=True,
        text=True,
        env=environment,
    )
    return result.stdout.strip()


def _commit(root: Path, message: str, time: Optional[int] = None) -> str:
    """Commit all files of the source tree and return its version.

    The commit is made at `time` [s since 1970], by default now.
    """
    if not (root / ".git").exists():
        _git(root, "init")
    _git(root, "add", "src")
    _git(root, "commit", "-m", message, time=time)
    if _git(root, "tag") == "":
        _git(root, "tag", "1.0.0")
    return _git(root, "describe", "--tags")


def _add_item(root: Path, item: str) -> None:
    """Let the source tree read a further item of the source group."""
    with (root / "src" / "source.cxx").open("a") as source:
        source.write(_NEW_ITEM_CXX.format(item=item))


def _make_namelist(tmp_path: Path, lines: list[str]) -> Namelist:
    """Create a namelist from the lines of an INI file."""
    ini_file = tmp_path / "test.ini"
    ini_file.write_text("\n".join(lines) + "\n")
    return Namelist(ini_file)


def _warnings(caplog: pytest.LogCaptureFixture, name: str) -> list[str]:
    """Return the warnings logged by a module of the package."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == f"microhh_processing_chain.{name}"
        and record.levelno >= logging.WARNING
    ]


@pytest.mark.parametrize(
    "version", ["2.0.2-609-gc31b5074", "2.0.2-611-gc5cbdea5-dirty"]
)
def test_version_is_read_from_executable(tmp_path: Path, version: str) -> None:
    executable = _make_executable(tmp_path, version)

    assert compatibility.read_executable_version(executable) == version


@pytest.mark.parametrize("version", [None, "not available"])
def test_executable_without_version(tmp_path: Path, version: Optional[str]) -> None:
    executable = _make_executable(tmp_path, version)

    assert compatibility.read_executable_version(executable) is None


def test_source_directory_is_found_from_build_folder(tmp_path: Path) -> None:
    root = _make_source_tree(tmp_path)
    executable = _make_executable(root / "build", None)

    assert compatibility.find_source_directory(executable) == root.resolve()
    assert compatibility.find_source_directory(_make_executable(tmp_path, None)) is None


def test_schema_needs_a_source_tree(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="is not a MicroHH source tree"):
        compatibility.read_ini_schema(tmp_path)


def test_schema_holds_items_types_and_switch_values(tmp_path: Path) -> None:
    schema = compatibility.read_ini_schema(_make_source_tree(tmp_path))

    assert schema.items == {
        "master": {"npx", "npy", "wallclocklimit"},
        "time": {"starttime", "endtime"},
        "boundary": {"sbot"},
        # No items of commented-out calls; the call over several lines is read.
        "source": {"swsource", "sourcelist", "swvmr", "sw_profile", "name"},
    }
    # Items read through a variable name accept the string literals of the file.
    assert schema.dynamic_items == {"land_surface": {"", "lai", "land_surface"}}
    assert schema.types[("source", "swsource")] == {"std::string"}
    assert schema.types[("source", "swvmr")] == {"bool"}
    # A string compared with a single literal is not a switch.
    assert schema.switch_values == {("source", "swsource"): {"0", "gaussian"}}


def test_missing_version_uses_working_tree(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = _make_source_tree(tmp_path)

    with caplog.at_level(logging.WARNING):
        schema = compatibility.read_ini_schema(root, None)

    assert not schema.exact
    assert schema.source == f"working tree of {root}"
    assert len(_warnings(caplog, "compatibility")) == 1
    assert "holds no git version" in _warnings(caplog, "compatibility")[0]


@pytest.mark.parametrize("version", ["2.0.2-609-gc31b5074", "--upload-pack=x"])
def test_unknown_commit_uses_working_tree(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, version: str
) -> None:
    root = _make_source_tree(tmp_path)

    with caplog.at_level(logging.WARNING):
        schema = compatibility.read_ini_schema(root, version)

    assert not schema.exact
    assert schema.source == f"working tree of {root}"
    assert "swsource" in schema.items["source"]
    assert len(_warnings(caplog, "compatibility")) == 1
    assert f"Cannot read MicroHH {version}" in _warnings(caplog, "compatibility")[0]


@requires_git
def test_clean_build_is_read_from_its_commit(tmp_path: Path) -> None:
    root = _make_source_tree(tmp_path)
    version = _commit(root, "first")
    _add_item(root, "committed_later")
    _commit(root, "second")
    _add_item(root, "uncommitted")

    schema = compatibility.read_ini_schema(root, version)

    assert schema.exact
    assert schema.version == version
    assert schema.source.startswith("commit ")
    assert schema.items["source"] == {
        "swsource",
        "sourcelist",
        "swvmr",
        "sw_profile",
        "name",
    }


@requires_git
def test_dirty_build_at_head_uses_working_tree(tmp_path: Path) -> None:
    root = _make_source_tree(tmp_path)
    version = _commit(root, "first")
    _add_item(root, "uncommitted")

    schema = compatibility.read_ini_schema(root, f"{version}-dirty")

    assert not schema.exact
    assert schema.source == f"working tree of {root}"
    assert "uncommitted" in schema.items["source"]


@requires_git
def test_dirty_build_of_older_commit_uses_its_commit(tmp_path: Path) -> None:
    root = _make_source_tree(tmp_path)
    version = _commit(root, "first")
    _add_item(root, "committed_later")
    _commit(root, "second")

    schema = compatibility.read_ini_schema(root, f"{version}-dirty")

    assert not schema.exact
    assert schema.source.endswith("without the uncommitted changes of the build")
    assert "committed_later" not in schema.items["source"]


def _make_outdated_build(tmp_path: Path, suffix: str = "") -> tuple[Path, Path]:
    """Create an executable linked one commit after its version was set.

    ``cmake`` ran at the first commit, ``make`` after the second one, which
    reads the item ``before_link``.
    """
    root = _make_source_tree(tmp_path)
    version = _commit(root, "first", time=_FIRST_COMMIT_TIME)
    _add_item(root, "before_link")
    _commit(root, "second", time=_LINK_TIME - 100)
    executable = _make_executable(root / "build", version + suffix)
    os.utime(executable, (_LINK_TIME, _LINK_TIME))
    return root, executable


def _read_schema(root: Path, executable: Path) -> compatibility.IniSchema:
    """Read the schema of an executable."""
    version = compatibility.read_executable_version(executable)
    return compatibility.read_ini_schema(root, version, executable)


@requires_git
@pytest.mark.parametrize("suffix", ["", "-dirty"])
def test_outdated_version_uses_working_tree_at_link_commit(
    tmp_path: Path, suffix: str
) -> None:
    root, executable = _make_outdated_build(tmp_path, suffix)

    schema = _read_schema(root, executable)

    assert not schema.exact
    assert schema.source.startswith(f"working tree of {root} (")
    assert "outdated" in schema.source
    assert "before_link" in schema.items["source"]


@requires_git
@pytest.mark.parametrize("suffix", ["", "-dirty"])
def test_outdated_version_uses_link_commit(tmp_path: Path, suffix: str) -> None:
    root, executable = _make_outdated_build(tmp_path, suffix)
    link_commit = _git(root, "rev-parse", "HEAD")
    _add_item(root, "after_link")
    _commit(root, "third", time=_LINK_TIME + 100)

    schema = _read_schema(root, executable)

    assert not schema.exact
    assert schema.source.startswith(f"commit {link_commit[:10]} of {root} (")
    assert "before_link" in schema.items["source"]
    assert "after_link" not in schema.items["source"]


@requires_git
def test_current_version_stays_exact_after_later_commits(tmp_path: Path) -> None:
    root = _make_source_tree(tmp_path)
    version = _commit(root, "first", time=_FIRST_COMMIT_TIME)
    executable = _make_executable(root / "build", version)
    os.utime(executable, (_LINK_TIME, _LINK_TIME))
    _add_item(root, "after_link")
    _commit(root, "second", time=_LINK_TIME + 100)

    schema = _read_schema(root, executable)

    assert schema.exact
    assert "after_link" not in schema.items["source"]


@requires_git
@pytest.mark.parametrize("case", ["outside the source tree", "before the reflog"])
def test_unknown_link_commit_uses_version(tmp_path: Path, case: str) -> None:
    root, executable = _make_outdated_build(tmp_path)
    if case == "outside the source tree":
        executable = Path(shutil.copy2(executable, tmp_path / "microhh"))
    else:
        time = _FIRST_COMMIT_TIME - 100
        os.utime(executable, (time, time))

    schema = _read_schema(root, executable)

    assert schema.exact
    assert "before_link" not in schema.items["source"]


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (
            [
                "[source]",
                "swsource=gaussian",
                "sourcelist=ch4,co2",
                "swvmr=true,False",
                "sw_profile=1",
                "name=anything",
            ],
            [],
        ),
        (["[source]", "swsource=0"], []),
        (["[boundary]", "sbot[th]=0.1"], []),
        (["[land_surface]", "lai=2"], []),
        (["[chemistry]"], []),
        (
            ["[land_surface]", "switerseb=1"],
            ["[land_surface] switerseb: not read by this version"],
        ),
        (
            ["[source]", "loadtime=60", "sourcelist=ch4"],
            ["[source] loadtime: not read by this version"],
        ),
        (
            ["[boundary]", "stop[th]=0.1"],
            ["[boundary] stop[th]: not read by this version"],
        ),
        (
            ["[chemistry]", "swchemistry=1"],
            ["[chemistry]: group not read by this version"],
        ),
        (
            ["[source]", "swsource=3d"],
            ["[source] swsource=3d: unsupported value (supported: 0, gaussian)"],
        ),
        (
            ["[source]", "sw_profile=2"],
            [
                "[source] sw_profile=2: this version reads a true/false switch "
                "(0, 1, true or false)"
            ],
        ),
        (
            ["[source]", "swvmr=true,maybe"],
            [
                "[source] swvmr=true,maybe: this version reads a true/false switch "
                "(0, 1, true or false)"
            ],
        ),
    ],
)
def test_ini_problems(tmp_path: Path, lines: list[str], expected: list[str]) -> None:
    schema = compatibility.read_ini_schema(_make_source_tree(tmp_path))

    problems = compatibility.find_ini_problems(_make_namelist(tmp_path, lines), schema)

    assert problems == expected


def _make_preprocessing(
    tmp_path: Path,
    executable: Path,
    source: list[str],
    microhh_source_path: Optional[Path] = None,
) -> pre.PreProcessing:
    """Create a pre-processing object for a case with the given source group."""
    case_directory = tmp_path / "test.compatibility"
    case_directory.mkdir()
    lines = ["[master]", "npx=1", "npy=1", "", "[time]", "starttime=0", "endtime=60"]
    (case_directory / "test.ini").write_text("\n".join([*lines, "", *source, ""]))

    setup = cscs.AlpsSetup(
        cluster="eiger",
        processor="cpu",
        account="test",
        run_time="01:00:00",
        partition="normal",
    )
    return pre.PreProcessing(
        init.read_case(case_directory),
        setup,
        microhh_executable_path=executable,
        microhh_source_path=microhh_source_path,
    )


@requires_git
def test_unsupported_ini_raises_for_clean_build(tmp_path: Path) -> None:
    root = _make_source_tree(tmp_path)
    version = _commit(root, "first")
    executable = _make_executable(root / "build", version)
    pre_processing = _make_preprocessing(
        tmp_path, executable, ["[source]", "swsource=3d", "loadtime=60"]
    )

    with pytest.raises(ValueError, match="is not compatible") as error:
        pre_processing._check_ini_compatibility()

    assert f"test.ini is not compatible with MicroHH {version}" in str(error.value)
    assert str(error.value).splitlines()[1:] == [
        "  [source] swsource=3d: unsupported value (supported: 0, gaussian)",
        "  [source] loadtime: not read by this version",
    ]


@requires_git
def test_supported_ini_passes_for_clean_build(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = _make_source_tree(tmp_path)
    executable = _make_executable(root / "build", _commit(root, "first"))
    pre_processing = _make_preprocessing(
        tmp_path, executable, ["[source]", "swsource=gaussian", "sourcelist=ch4"]
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        pre_processing._check_ini_compatibility()

    assert _warnings(caplog, "preprocessing") == []
    assert _warnings(caplog, "compatibility") == []


@requires_git
def test_unsupported_ini_warns_for_dirty_build(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = _make_source_tree(tmp_path)
    version = _commit(root, "first")
    executable = _make_executable(root / "build", f"{version}-dirty")
    pre_processing = _make_preprocessing(
        tmp_path, executable, ["[source]", "loadtime=60"]
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        pre_processing._check_ini_compatibility()

    warnings = _warnings(caplog, "preprocessing")
    assert len(warnings) == 1
    assert "[source] loadtime: not read by this version" in warnings[0]
    assert "not raised as an error" in warnings[0]


@requires_git
def test_outdated_clean_build_warns_only_for_unknown_items(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _, executable = _make_outdated_build(tmp_path)
    pre_processing = _make_preprocessing(
        tmp_path, executable, ["[source]", "before_link=60", "loadtime=60"]
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        pre_processing._check_ini_compatibility()

    warnings = _warnings(caplog, "preprocessing")
    assert len(warnings) == 1
    assert "[source] loadtime: not read by this version" in warnings[0]
    assert "before_link" not in warnings[0]
    assert "run cmake again" in warnings[0]


def test_check_is_skipped_without_source_tree(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    executable = _make_executable(tmp_path, "2.0.2-609-gc31b5074")
    pre_processing = _make_preprocessing(
        tmp_path, executable, ["[source]", "loadtime=60"]
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        pre_processing._check_ini_compatibility()

    assert pre_processing.microhh_source_path is None
    warnings = _warnings(caplog, "preprocessing")
    assert len(warnings) == 1
    assert "No MicroHH source tree found" in warnings[0]


@requires_git
def test_source_path_of_moved_executable_can_be_given(tmp_path: Path) -> None:
    root = _make_source_tree(tmp_path)
    executable = _make_executable(tmp_path, _commit(root, "first"))
    pre_processing = _make_preprocessing(
        tmp_path, executable, ["[source]", "loadtime=60"], microhh_source_path=root
    )

    with pytest.raises(ValueError, match="loadtime: not read by this version"):
        pre_processing._check_ini_compatibility()


def test_invalid_source_path_raises(tmp_path: Path) -> None:
    executable = _make_executable(tmp_path, None)

    with pytest.raises(ValueError, match="is not the root of a MicroHH source tree"):
        _make_preprocessing(tmp_path, executable, [], microhh_source_path=tmp_path)
