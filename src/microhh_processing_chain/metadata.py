"""Describe converted MicroHH output: units, the case and where it came from.

Every NetCDF file written from the binary output of a case gets the attributes
built here, so that a file can be used and traced without the case directory:

- the data variable gets ``units`` and ``long_name``, and a tracer its name, gas
  and molar mass;
- the global attributes describe the case (grid, start time), the model
  (MicroHH version from the run logs, precision, Slurm jobs), this package
  (version and commit) and the input (the ``.ini`` file as text, checksums);
- ``history`` gets one line per write.

The files hold no creation date and no host name, so that converting the same
output with the same versions gives the same attributes. The sources of a case
are not part of these files; they are in the file written by
:func:`microhh_processing_chain.convert_output.write_sources_file`,
which the global attribute ``sources_file`` names.

Units and names follow the MicroHH source (``fields.cxx``, ``cross.cxx``,
``thermo_*.cxx``; checked on ``develop_openbc_ueff_veff`` at ``0c8a7df4``).
"""

import functools
import hashlib
import logging
import platform
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import netCDF4
import numpy as np
import pandas as pd

import microhh_processing_chain
import microhh_processing_chain.initialisation as init
import microhh_processing_chain.sources as sources
from microhh_processing_chain import binary_output
from microhh_processing_chain.binary_output import AttrValue, OutputMetadata
from microhh_processing_chain.constants import GAS_MOLAR_MASS

logger = logging.getLogger(__name__)

METADATA_VERSION = "1"
MODEL = "MicroHH"
PROCESSING_CHAIN = "microhh_processing_chain"
UNKNOWN = "unknown"

MASS_MIXING_RATIO_UNITS = "kg kg-1"
VOLUME_MIXING_RATIO_UNITS = "mol mol-1"

# Long name and units of the fields of MicroHH, as in its source.
FIELDS: dict[str, tuple[str, str]] = {
    "u": ("U velocity", "m s-1"),
    "v": ("V velocity", "m s-1"),
    "w": ("Vertical velocity", "m s-1"),
    "p": ("Perturbation pressure divided by density", "m2 s-2"),
    "b": ("Buoyancy", "m s-2"),
    "th": ("Potential temperature", "K"),
    "thl": ("Liquid water potential temperature", "K"),
    "qt": ("Total water mixing ratio", "kg kg-1"),
    "qr": ("Rain water specific humidity", "kg kg-1"),
    "qs": ("Snow specific humidity", "kg kg-1"),
    "qg": ("Graupel specific humidity", "kg kg-1"),
    "nr": ("Number density rain", "m-3"),
    "sgstke": ("SGS TKE", "m2 s-2"),
    "evisc": ("Eddy viscosity", "m2 s-1"),
}

# Cross-sections that MicroHH derives from a field, by the end of their name.
_SUFFIXES = (
    "_fluxbot",
    "_fluxtop",
    "_lngrad",
    "_path",
    "_ueff",
    "_veff",
    "_bot",
    "_top",
)

_COORDINATE_ATTRS: dict[str, dict[str, AttrValue]] = {
    "time": {"long_name": "Time"},
    "x": {"long_name": "x at the cell centre"},
    "xh": {"long_name": "x at the cell face"},
    "y": {"long_name": "y at the cell centre"},
    "yh": {"long_name": "y at the cell face"},
    "z": {"long_name": "Full level height"},
    "zh": {"long_name": "Half level height"},
}

_LOG_HEAD_BYTES = 65536
_GIT_HASH_PATTERN = re.compile(r"Microhh git-hash:\s*(\S+)", re.IGNORECASE)
_PRECISION_PATTERN = re.compile(r"^Precision:\s*(\w+)", re.IGNORECASE | re.MULTILINE)
_MODE_PATTERN = re.compile(r"^Simulation mode:\s*(\w+)", re.IGNORECASE | re.MULTILINE)
_JOB_ID_PATTERN = re.compile(r"_(\d+)\.out$")
_CROSS_FILE_PATTERN = re.compile(r"^(?P<variable>.+)\.(?P<mode>xy|xz|yz)\.nc$")


@dataclass(frozen=True)
class ModelRun:
    """What the logs of a case tell about the model that wrote its output.

    Attributes:
        versions: Distinct ``git describe`` strings of the MicroHH executables,
            in the order of the logs. A restarted run can have several.
        precisions: Distinct floating point precisions, e.g. ``"single"``.
        logs: Names of the logs that were read.
        job_ids: Slurm job ids in the names of these logs.
    """

    versions: tuple[str, ...] = ()
    precisions: tuple[str, ...] = ()
    logs: tuple[str, ...] = ()
    job_ids: tuple[str, ...] = ()


def read_model_run(case: init.Case) -> ModelRun:
    """Read the MicroHH version and precision from the logs of a case.

    MicroHH prints ``Microhh git-hash: <git describe>`` at its start. Every
    ``*.out`` file of the case directory with this line is read. If some of
    them are logs of the simulation (``Simulation mode: run``), only these
    count, so that the version of an ``init`` run with another executable is
    left out.

    Args:
        case: :class:`init.Case` whose directory holds the logs.

    Returns:
        Versions, precisions, log names and Slurm job ids. All are empty if
        no log names a version.
    """
    found: list[tuple[str, str, str, str]] = []
    for log in sorted(case.directory.glob("*.out")):
        try:
            with log.open(errors="replace") as handle:
                head = handle.read(_LOG_HEAD_BYTES)
        except OSError:
            continue
        version = _GIT_HASH_PATTERN.search(head)
        if version is None:
            continue
        precision = _PRECISION_PATTERN.search(head)
        mode = _MODE_PATTERN.search(head)
        found.append(
            (
                log.name,
                version.group(1),
                precision.group(1).lower() if precision else "",
                mode.group(1).lower() if mode else "",
            )
        )

    runs = [entry for entry in found if entry[3] == "run"] or found
    job_ids = [_JOB_ID_PATTERN.search(entry[0]) for entry in runs]
    return ModelRun(
        versions=_distinct(entry[1] for entry in runs),
        precisions=_distinct(entry[2] for entry in runs if entry[2]),
        logs=tuple(entry[0] for entry in runs),
        job_ids=_distinct(match.group(1) for match in job_ids if match),
    )


def _distinct(values: Iterable[str]) -> tuple[str, ...]:
    """Return the distinct strings of an iterable in their first order."""
    return tuple(dict.fromkeys(values))


def _as_float(value: object) -> float:
    """Return a value of an ``.ini`` file as a float."""
    return float(np.asarray(value, dtype=float))


def file_sha256(path: Path) -> str:
    """Return the SHA-256 checksum of a file as hexadecimal digits."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@functools.lru_cache(maxsize=1)
def processing_chain_commit() -> Optional[str]:
    """Return the git commit of this package, or None outside a git checkout.

    The version of an editable install is the one at the time of the install,
    so the commit of the checkout is read as well. ``-dirty`` is added if
    tracked files have changes that are not committed.
    """
    package = Path(microhh_processing_chain.__file__).resolve().parent

    def git(*args: str) -> Optional[str]:
        try:
            result = subprocess.run(
                ["git", "-C", str(package), *args],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    # A package installed inside another repository is not tracked by it.
    if git("ls-files", "--error-unmatch", "__init__.py") is None:
        return None
    commit = git("rev-parse", "HEAD")
    if not commit:
        return None
    changes = git("status", "--porcelain", "--untracked-files=no")
    return f"{commit}-dirty" if changes else commit


def variable_attrs(
    variable: str,
    tracer_units: Optional[dict[str, Optional[str]]] = None,
    gas_units: str = MASS_MIXING_RATIO_UNITS,
    scalars: tuple[str, ...] = (),
) -> dict[str, AttrValue]:
    """Return the attributes of a MicroHH output variable.

    A cross-section derived from a field (``_path``, ``_ueff``, ``_veff``,
    ``_bot``, ``_top``, ``_fluxbot``, ``_fluxtop``, ``_lngrad``) takes its
    attributes from that field. MicroHH itself has no units for a passive
    scalar; here a scalar emitted by a source is a mass mixing ratio [kg kg-1],
    or a volume mixing ratio [mol mol-1] if the source has ``swvmr``, because
    MicroHH then takes the strength in kmol s-1 instead of kg s-1.

    Args:
        variable: Name of the variable, e.g. ``"u"`` or ``"ch4_path"``.
        tracer_units: Units of the scalars that sources emit, by name. None as
            units marks a scalar whose sources disagree.
        gas_units: Units of a scalar without a source that is named after a
            gas of :data:`~microhh_processing_chain.constants.GAS_MOLAR_MASS`.
        scalars: Other passive scalars of the run (``[fields] slist``).

    Returns:
        ``long_name`` and, where they are known, ``units``. A tracer also has
        ``tracer`` and, if its gas is known, ``gas`` and ``molar_mass``
        [g mol-1]. Empty for a variable that is not known, after a warning.
    """
    tracers = tracer_units or {}

    def base_attrs(name: str) -> Optional[dict[str, AttrValue]]:
        if name in tracers:
            return _scalar_attrs(name, tracers[name])
        if name in FIELDS:
            long_name, units = FIELDS[name]
            return {"long_name": long_name, "units": units}
        gas = sources.tracer_gas(name)
        if name in scalars or name.lower() in GAS_MOLAR_MASS:
            return _scalar_attrs(name, gas_units if gas else None)
        return None

    attrs = base_attrs(variable)
    if attrs is not None:
        return attrs
    for suffix in _SUFFIXES:
        if variable.endswith(suffix):
            base = base_attrs(variable[: -len(suffix)])
            if base is not None:
                return _derived_attrs(variable[: -len(suffix)], suffix, base)

    logger.warning(
        "'%s' is not a known MicroHH variable. It gets no units and no long name.",
        variable,
    )
    return {}


def _scalar_attrs(name: str, units: Optional[str]) -> dict[str, AttrValue]:
    """Return the attributes of a passive scalar."""
    kinds = {
        MASS_MIXING_RATIO_UNITS: "mass mixing ratio",
        VOLUME_MIXING_RATIO_UNITS: "volume mixing ratio",
    }
    attrs: dict[str, AttrValue] = {"long_name": name}
    if units is not None:
        attrs = {"long_name": f"{name} {kinds[units]}", "units": units}
    attrs["tracer"] = name
    gas = sources.tracer_gas(name)
    if gas is not None:
        attrs["gas"] = gas
        attrs["molar_mass"] = GAS_MOLAR_MASS[gas.lower()]
        attrs["molar_mass_units"] = "g mol-1"
    return attrs


def _derived_attrs(
    name: str, suffix: str, base: dict[str, AttrValue]
) -> dict[str, AttrValue]:
    """Return the attributes of a cross-section derived from the field ``name``."""
    long_name = str(base["long_name"])
    units = base.get("units")
    attrs = {key: value for key, value in base.items() if key != "units"}

    if suffix == "_path":
        attrs["long_name"] = f"{long_name} path"
        if units == MASS_MIXING_RATIO_UNITS:
            attrs["units"] = "kg m-2"
        elif units is not None:
            attrs["units"] = f"{units} kg m-2"
        attrs["description"] = (
            f"Vertical integral of rhoref * {name} * dz over the full depth"
        )
    elif suffix in ("_ueff", "_veff"):
        wind = suffix[1]
        attrs["long_name"] = f"{long_name} weighted mean {wind.upper()} velocity"
        attrs["units"] = "m s-1"
        attrs["description"] = (
            f"Vertical mean of {wind}, weighted with rhoref * {name} * dz, in the "
            f"frame of the ground ({wind}trans added). Columns without {name} "
            "hold the fill value."
        )
    elif suffix in ("_bot", "_top"):
        side = "bottom" if suffix == "_bot" else "top"
        attrs["long_name"] = f"{long_name} at the {side} boundary"
        if units is not None:
            attrs["units"] = units
    elif suffix in ("_fluxbot", "_fluxtop"):
        side = "bottom" if suffix == "_fluxbot" else "top"
        attrs["long_name"] = f"Flux of {long_name} at the {side} boundary"
        if units == "m s-1":
            attrs["units"] = "m2 s-2"
        elif units is not None:
            attrs["units"] = f"{units} m s-1"
    else:
        # The logarithm of a gradient has no units of its own.
        attrs["long_name"] = f"Logarithm of the gradient of {long_name}"
    return attrs


@dataclass(frozen=True)
class CaseMetadata:
    """Metadata of a case, for all NetCDF files written from its output.

    It holds plain values only, so it can be sent to the worker processes of
    the conversion. Build it with :meth:`from_case`.

    Attributes:
        global_attrs: Global attributes that describe the case, the model,
            this package and the input.
        history: Line for the global ``history`` attribute.
        tracer_units: Units of the scalars that sources emit, by name.
        gas_units: Units of a scalar without a source that is named after a
            gas.
        scalars: Passive scalars of the run (``[fields] slist``).
    """

    global_attrs: dict[str, AttrValue] = field(default_factory=dict)
    history: str = ""
    tracer_units: dict[str, Optional[str]] = field(default_factory=dict)
    gas_units: str = MASS_MIXING_RATIO_UNITS
    scalars: tuple[str, ...] = ()

    @classmethod
    def from_case(cls, case: init.Case) -> "CaseMetadata":
        """Collect the metadata of a case from its directory.

        Args:
            case: :class:`init.Case` with the ``.ini`` file, the logs and the
                input files.

        Returns:
            Metadata of the case.
        """
        tracer_units, gas_units = scalar_units(case)
        slist = case.config.get("fields", "slist", [])
        attrs = _global_attrs(case)
        history = (
            f"{PROCESSING_CHAIN} {attrs['processing_chain_version']}: {MODEL} "
            f"{attrs['model_version']}, case {attrs['case_id']}, "
            f"{attrs['ini_file']} sha256 {str(attrs['ini_sha256'])[:12]}"
        )
        return cls(
            global_attrs=attrs,
            history=history,
            tracer_units=tracer_units,
            gas_units=gas_units,
            scalars=tuple(str(name) for name in np.atleast_1d(slist)),
        )

    def variable_attrs(self, variable: str) -> dict[str, AttrValue]:
        """Return the attributes of a variable of this case.

        Args:
            variable: Name of the variable, e.g. ``"u"`` or ``"ch4_path"``.
        """
        return variable_attrs(variable, self.tracer_units, self.gas_units, self.scalars)

    def describe(self, variable: str, mode: Optional[str] = None) -> OutputMetadata:
        """Return the metadata of the NetCDF file of a variable.

        Args:
            variable: Name of the variable.
            mode: Cross-section mode (``"xy"``, ``"xz"``, ``"yz"``), or None
                for a 3D field.
        """
        attrs = dict(self.global_attrs)
        attrs["output_type"] = "3d" if mode is None else f"cross-section {mode}"
        return OutputMetadata(
            global_attrs=attrs,
            variable_attrs=self.variable_attrs(variable),
            coordinate_attrs=_COORDINATE_ATTRS,
            history=self.history,
        )


def scalar_units(case: init.Case) -> tuple[dict[str, Optional[str]], str]:
    """Return the units of the scalars of a case.

    Args:
        case: :class:`init.Case` with the ``[source]`` settings.

    Returns:
        The units of every scalar that a source emits, by name, with None for
        a scalar whose sources differ in ``swvmr``; and the units of a scalar
        without a source that is named after a gas: a volume mixing ratio if
        all sources have ``swvmr``, a mass mixing ratio otherwise. Without
        emitted scalars if the sources cannot be read, after a warning.
    """
    if not sources.has_sources(case):
        return {}, MASS_MIXING_RATIO_UNITS

    try:
        parameters = sources.source_parameters(case)
    except (OSError, KeyError, ValueError) as error:
        # The output can be converted without the sources; only the units of
        # the tracers are then not known.
        logger.warning(
            "The sources of %s cannot be read, so its tracers get no units: %s",
            case.full_name,
            error,
        )
        return {}, MASS_MIXING_RATIO_UNITS
    tracers = parameters["sourcelist"].values.astype(str)
    swvmr = parameters["swvmr"].values.astype(bool)
    units: dict[str, Optional[str]] = {}
    for tracer in dict.fromkeys(tracers.tolist()):
        switches = set(swvmr[tracers == tracer].tolist())
        if len(switches) > 1:
            logger.warning(
                "The sources of '%s' differ in '[source] swvmr'. It gets no units.",
                tracer,
            )
            units[tracer] = None
        elif switches == {True}:
            units[tracer] = VOLUME_MIXING_RATIO_UNITS
        else:
            units[tracer] = MASS_MIXING_RATIO_UNITS
    all_vmr = bool(swvmr.size and swvmr.all())
    return units, VOLUME_MIXING_RATIO_UNITS if all_vmr else MASS_MIXING_RATIO_UNITS


def _global_attrs(case: init.Case) -> dict[str, AttrValue]:
    """Return the global attributes of the files of a case."""
    attrs: dict[str, AttrValue] = {
        "metadata_version": METADATA_VERSION,
        "case_id": case.full_name,
        "case_name": case.name,
        "case_directory": str(case.directory.absolute()),
    }
    start = _start_time_utc(case)
    if start is not None:
        attrs["start_time_utc"] = start

    grid = case.config["grid"]
    for key in ("itot", "jtot", "ktot"):
        attrs[key] = int(_as_float(grid[key]))
    # MicroHH needs the domain size, but the conversion does not.
    for key in ("xsize", "ysize", "zsize", "lat", "lon"):
        if key in grid:
            attrs[key] = _as_float(grid[key])
    if "xsize" in grid and "ysize" in grid:
        attrs["dx"], attrs["dy"] = case.grid_spacing()
    for key in ("utrans", "vtrans"):
        attrs[key] = _as_float(grid.get(key, 0.0))

    run = read_model_run(case)
    attrs["model"] = MODEL
    attrs["model_version"] = ", ".join(run.versions) or UNKNOWN
    attrs["model_precision"] = ", ".join(run.precisions) or UNKNOWN
    attrs["model_logs"] = ", ".join(run.logs)
    attrs["slurm_job_ids"] = ", ".join(run.job_ids)

    attrs["processing_chain"] = PROCESSING_CHAIN
    attrs["processing_chain_version"] = microhh_processing_chain.__version__
    commit = processing_chain_commit()
    if commit is not None:
        attrs["processing_chain_commit"] = commit
    attrs["python_version"] = platform.python_version()
    attrs["numpy_version"] = np.__version__
    attrs["netcdf4_version"] = netCDF4.__version__

    ini = case.ini_file_path
    attrs["ini_file"] = ini.name
    attrs["ini_sha256"] = file_sha256(ini)
    attrs["ini"] = ini.read_text(errors="replace")
    inputs = {"input": case.initial_conditions_file_path}
    if sources.is_3d_source(case):
        inputs["source"] = sources.source_3d_file_path(case)
    for key, path in inputs.items():
        if path.is_file():
            attrs[f"{key}_file"] = path.name
            attrs[f"{key}_sha256"] = file_sha256(path)
    if sources.has_sources(case):
        attrs["sources_file"] = sources.sources_file_path(case).name
    return attrs


def _start_time_utc(case: init.Case) -> Optional[str]:
    """Return ``[time] datetime_utc`` as an ISO 8601 string, or None."""
    value = case.config.get("time", "datetime_utc")
    if value is None or str(value).strip() == "":
        return None
    try:
        timestamp = pd.Timestamp(str(value))
    except (ValueError, TypeError):
        return str(value)
    if timestamp is pd.NaT:
        return str(value)
    if timestamp.tz is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp_file(
    case: init.Case,
    path: Union[str, Path],
    variable: Optional[str] = None,
) -> None:
    """Write the metadata of a case into a NetCDF file that exists already.

    For files that were converted without metadata, or written by other code.
    Only attributes are written; the data stay as they are. A file that has
    no variable named ``variable`` gets the global attributes only, as the
    statistics files of MicroHH, which have their own units.

    Args:
        case: :class:`init.Case` that the file belongs to.
        path: NetCDF file to change in place.
        variable: Data variable that gets the units and the long name. Defaults
            to the name of the file up to the first dot, as in ``<variable>.nc``
            and ``<variable>.<mode>.nc``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist.")
    cross = _CROSS_FILE_PATTERN.match(path.name)
    name = variable
    if name is None:
        name = cross.group("variable") if cross else path.name.split(".")[0]

    case_metadata = CaseMetadata.from_case(case)
    with netCDF4.Dataset(path, "a") as dataset:
        if name in dataset.variables:
            mode = cross.group("mode") if cross else None
            described = case_metadata.describe(name, mode)
            target: Optional[str] = name
        else:
            described = OutputMetadata(
                global_attrs=case_metadata.global_attrs,
                coordinate_attrs={},
                history=case_metadata.history,
            )
            target = None
        binary_output.write_metadata(
            dataset, target, described, "metadata added to the existing file"
        )


__all__ = [
    "FIELDS",
    "METADATA_VERSION",
    "CaseMetadata",
    "ModelRun",
    "file_sha256",
    "processing_chain_commit",
    "read_model_run",
    "scalar_units",
    "stamp_file",
    "variable_attrs",
]
