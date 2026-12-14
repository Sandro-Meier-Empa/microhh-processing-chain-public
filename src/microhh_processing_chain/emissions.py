"""Build MicroHH 3D emission input (``swsource=3d``) for tracer point sources.

With ``[source] swsource=3d`` MicroHH adds the field in
``<tracer>_emission.<time>`` to the tendency of ``<tracer>``. The field holds
the lowest ``[source] ktot`` levels and is in [kg kg-1 s-1]. With
``[source] swtimedep`` MicroHH loads the fields at every multiple of
``[source] loadtime`` and interpolates linearly between them (``source_3d.cxx``).

The source shapes are made with :class:`microhhpy.chem.Emission_input`, which
normalises them with the base-state density, so the density here must be the
one MicroHH computes from the initial profiles.
"""

import logging
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Optional, Union, cast

import microhhpy
import numpy as np
import xarray as xr

import microhh_processing_chain.initialisation as init
import microhh_processing_chain.io as io
from microhh_processing_chain import sources

logger = logging.getLogger(__name__)

FloatType = Union[type[np.float32], type[np.float64]]

# Units accepted for the strength profiles.
_KG_PER_S = ("kg/s", "kg s-1", "kg s**-1")

# Relative difference between the prescribed emission and the one MicroHH
# applies between load times above which a warning is logged.
_SMEARING_TOLERANCE = 0.01

# Gaussian settings that a swsource=3d .ini file does not use.
_GAUSSIAN_ONLY_KEYS: tuple[str, ...] = (
    "source_x0",
    "source_y0",
    "source_z0",
    "sigma_x",
    "sigma_y",
    "sigma_z",
    "line_x",
    "line_y",
    "line_z",
    "strength",
    "swvmr",
    "swtimedep_strength",
    "swtimedep_location",
)


def create_3d_emission(
    case: init.Case,
    tracers: Sequence[str],
    x0: Sequence[float],
    y0: Sequence[float],
    z0: Sequence[float],
    strengths: Union[xr.Dataset, Sequence[float]],
    sigma_x: Optional[Sequence[float]] = None,
    sigma_y: Optional[Sequence[float]] = None,
    sigma_z: Optional[Sequence[float]] = None,
    loadtime: Optional[int] = None,
    dtype: FloatType = np.float64,
    overwrite: bool = False,
) -> dict[str, dict[str, object]]:
    """Write the 3D emission fields of point sources of passive tracers.

    Every source is a Gaussian blob, or a single grid cell when no ``sigma_*``
    is given. Each source emits exactly its strength, also on a stretched
    vertical grid. Load times with identical strengths share one file through
    hard links, so a release that switches on and off needs only a few files.

    The source position, extent and the strengths at the load times are
    written to :func:`sources.source_3d_file_path` for post-processing.

    Args:
        case: :class:`init.Case` with ``[grid]``, ``[time]``, ``[thermo]`` and
            a ``case_input.nc`` file holding ``/z`` and the initial profiles.
        tracers: Tracer emitted by each source, e.g. ``["ch4", "ch4"]``.
        x0: x-position of each source in the LES frame [m].
        y0: y-position of each source in the LES frame [m].
        z0: Height of each source [m].
        strengths: Emission of each source [kg s-1]. Either a constant value
            per source, or a dataset with ``strength(source, time)`` and the
            model time ``time_sec(time)`` [s], as returned by
            :func:`sources.create_strength_profiles` with ``to_unit="kg/s"``.
        sigma_x: Standard deviation of each Gaussian blob in x [m].
        sigma_y: Standard deviation of each Gaussian blob in y [m].
        sigma_z: Standard deviation of each Gaussian blob in z [m].
        loadtime: Interval between the emission fields [s]. Required when the
            strengths change in time; None writes one constant field.
        dtype: Floating-point precision of the MicroHH build.
        overwrite: Replace existing emission and metadata files of the tracers.

    Returns:
        ``{"source": {...}}`` settings for :meth:`init.Case.modify_ini`. They
        switch to ``swsource=3d`` and remove the Gaussian-only settings.

    Raises:
        ValueError: If the inputs have inconsistent lengths, a strength
            changes in time without ``loadtime``, the strength units are not
            [kg s-1], or a source lies outside the domain.
        FileExistsError: If emission or metadata files exist and
            ``overwrite`` is False.
    """
    tracers = [str(tracer) for tracer in tracers]
    nsources = len(tracers)
    positions = {
        name: _per_source(name, values, nsources)
        for name, values in (("x0", x0), ("y0", y0), ("z0", z0))
    }
    sigmas = _sigmas(sigma_x, sigma_y, sigma_z, nsources)
    times, profiles = _strength_profiles(strengths, nsources)

    if loadtime is None:
        if not np.allclose(profiles, profiles[:, :1]):
            raise ValueError(
                "The strengths change in time; set 'loadtime' to write "
                "time-dependent emission fields."
            )
        load_times = np.array([0])
        load_strengths = profiles[:, :1]
    else:
        if loadtime <= 0:
            raise ValueError("'loadtime' must be a positive number of seconds.")
        load_times = _load_times(case, loadtime)
        load_strengths = np.array(
            [np.interp(load_times, times, profile) for profile in profiles]
        )
        _warn_on_smearing(case, times, profiles, load_times, load_strengths)

    directory = Path(case.directory)
    metadata_path = sources.source_3d_file_path(case)
    _prepare_output(directory, sorted(set(tracers)), metadata_path, overwrite)

    shapes = _source_shapes(case, positions, sigmas)
    ktot = shapes.shape[1]

    iotimeprec = case.config.get("time", "iotimeprec", 0) or 0
    for tracer in dict.fromkeys(tracers):
        members = [i for i, name in enumerate(tracers) if name == tracer]
        written: dict[tuple[float, ...], Path] = {}
        for t, time in enumerate(load_times):
            path = directory / f"{tracer}_emission.{int(time / 10**iotimeprec):07d}"
            key = tuple(float(load_strengths[i, t]) for i in members)
            if key in written:
                _link_or_copy(written[key], path)
                continue
            field = np.tensordot(np.array(key), shapes[members], axes=1)
            field.astype(dtype).tofile(path)
            written[key] = path
        logger.info(
            "Wrote %d emission fields for %s (%d distinct) to %s.",
            load_times.size,
            tracer,
            len(written),
            directory,
        )

    _write_metadata(
        metadata_path, tracers, positions, sigmas, load_times, load_strengths
    )

    settings: dict[str, object] = {
        **dict.fromkeys(_GAUSSIAN_ONLY_KEYS),
        "swsource": "3d",
        "sourcelist": list(dict.fromkeys(tracers)),
        "ktot": ktot,
        "swtimedep": loadtime is not None,
        "loadtime": loadtime,
    }
    return {"source": settings}


def reference_density(case: init.Case) -> np.ndarray:
    """Return the base-state density MicroHH computes for a case [kg m-3].

    MicroHH keeps it at one without thermodynamics and for a Boussinesq base
    state, and derives it from the initial profiles and ``[thermo] pbot`` for
    an anelastic one (``thermo_dry.cxx``, ``thermo_moist.cxx``).

    Args:
        case: :class:`init.Case` with a ``case_input.nc`` file.

    Returns:
        Density on the full levels.

    Raises:
        ValueError: If ``[thermo] swthermo`` is not supported.
    """
    initial = io.open_initial_cond(case)
    z = cast(xr.DataArray, initial["/z"]).values.astype(float)
    swthermo = str(case.config.get("thermo", "swthermo", "0")).lower()
    swbasestate = str(case.config.get("thermo", "swbasestate", "")).lower()
    if swthermo in ("0", "buoy") or swbasestate == "boussinesq":
        return np.ones_like(z)

    zsize = float(case.config["grid"]["zsize"])
    pbot = float(case.config["thermo"]["pbot"])
    profiles = initial["/init"].dataset
    if swthermo == "dry":
        base_state = microhhpy.thermo.calc_dry_basestate(
            profiles["th"].values.astype(float), pbot, z, zsize
        )
    elif swthermo == "moist":
        base_state = microhhpy.thermo.calc_moist_basestate(
            profiles["thl"].values.astype(float),
            profiles["qt"].values.astype(float),
            pbot,
            z,
            zsize,
        )
    else:
        raise ValueError(f"Unsupported '[thermo] swthermo' {swthermo!r}.")
    return np.asarray(base_state["rho"], dtype=float)


def _per_source(name: str, values: Sequence[float], nsources: int) -> np.ndarray:
    """Return one float per source, or raise if the length does not match."""
    array = np.atleast_1d(np.asarray(values, dtype=float))
    if array.size != nsources:
        raise ValueError(f"'{name}' has {array.size} values for {nsources} sources.")
    return array


def _sigmas(
    sigma_x: Optional[Sequence[float]],
    sigma_y: Optional[Sequence[float]],
    sigma_z: Optional[Sequence[float]],
    nsources: int,
) -> Optional[dict[str, np.ndarray]]:
    """Return the blob widths, or None for single-cell sources."""
    given = [sigma is not None for sigma in (sigma_x, sigma_y, sigma_z)]
    if not any(given):
        return None
    if not all(given):
        raise ValueError("Give all of sigma_x, sigma_y and sigma_z, or none.")
    sigmas = {
        name: _per_source(name, cast(Sequence[float], values), nsources)
        for name, values in (
            ("sigma_x", sigma_x),
            ("sigma_y", sigma_y),
            ("sigma_z", sigma_z),
        )
    }
    if any(np.any(values <= 0) for values in sigmas.values()):
        raise ValueError("All sigma values must be positive.")
    return sigmas


def _strength_profiles(
    strengths: Union[xr.Dataset, Sequence[float]], nsources: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the profile times [s] and strengths [kg s-1] as ``(source, time)``."""
    if not isinstance(strengths, xr.Dataset):
        values = _per_source("strengths", strengths, nsources)
        return np.array([0.0]), values[:, None]

    strength = strengths["strength"]
    unit = strength.attrs.get("units", strength.attrs.get("unit"))
    if unit is not None and str(unit) not in _KG_PER_S:
        raise ValueError(
            f"Strengths must be in kg s-1, not {unit!r}; create them with "
            "sources.create_strength_profiles(..., to_unit='kg/s')."
        )
    if strength.sizes["source"] != nsources:
        raise ValueError(
            f"'strengths' has {strength.sizes['source']} sources for {nsources} "
            "tracers."
        )
    time_sec = strengths["time_sec"]
    if time_sec.ndim != 1 or time_sec.dims[0] not in strength.dims:
        raise ValueError(
            "'strengths' needs a one-dimensional 'time_sec' along the time "
            f"dimension of 'strength', got dimensions {time_sec.dims}."
        )
    profiles = strength.transpose("source", time_sec.dims[0]).values.astype(float)
    return time_sec.values.astype(float), profiles


def _load_times(case: init.Case, loadtime: int) -> np.ndarray:
    """Return the load times MicroHH reads between start and end time [s].

    MicroHH loads the fields before and after the current time, so the first
    and last load times enclose ``[time] starttime`` and ``endtime``.
    """
    starttime = float(case.config["time"]["starttime"])
    endtime = float(case.config["time"]["endtime"])
    first = int(starttime // loadtime) * loadtime
    last = int(np.ceil(endtime / loadtime)) * loadtime
    return np.arange(first, last + 1, loadtime)


def _warn_on_smearing(
    case: init.Case,
    times: np.ndarray,
    profiles: np.ndarray,
    load_times: np.ndarray,
    load_strengths: np.ndarray,
) -> None:
    """Warn if MicroHH's interpolation changes the emitted mass of a source.

    A change faster than ``loadtime``, like the edge of a short release, is
    smeared over one load interval, which changes the emitted mass.
    """
    start = float(case.config["time"]["starttime"])
    end = float(case.config["time"]["endtime"])
    inside = (times > start) & (times < end)
    nodes = np.union1d(np.union1d(times[inside], load_times), [start, end])
    nodes = nodes[(nodes >= start) & (nodes <= end)]

    for i, (profile, sampled) in enumerate(zip(profiles, load_strengths)):
        prescribed = np.trapezoid(np.interp(nodes, times, profile), nodes)
        applied = np.trapezoid(np.interp(nodes, load_times, sampled), nodes)
        if abs(applied - prescribed) > _SMEARING_TOLERANCE * abs(prescribed):
            logger.warning(
                "Source %d emits %.4g kg instead of %.4g kg between %g s and %g s, "
                "because MicroHH interpolates the strength between load times. "
                "Use a shorter 'loadtime' to resolve its changes.",
                i,
                applied,
                prescribed,
                start,
                end,
            )


def _prepare_output(
    directory: Path, tracers: list[str], metadata_path: Path, overwrite: bool
) -> None:
    """Remove existing output of the tracers, or raise if it must be kept."""
    existing = [
        path
        for tracer in tracers
        for path in directory.glob(f"{tracer}_emission.*")
        if path.suffix[1:].isdigit()
    ]
    if metadata_path.exists():
        existing.append(metadata_path)
    if existing and not overwrite:
        raise FileExistsError(
            "Emission input exists already; pass overwrite=True to replace: "
            + ", ".join(path.name for path in sorted(existing))
        )
    # Unlink rather than overwrite, as a field can be a hard link to another.
    for path in existing:
        path.unlink()


def _source_shapes(
    case: init.Case,
    positions: dict[str, np.ndarray],
    sigmas: Optional[dict[str, np.ndarray]],
) -> np.ndarray:
    """Return the emission field of every source for 1 kg s-1 [kg kg-1 s-1].

    Returns:
        Array ``(source, ktot, jtot, itot)``, clipped to the highest level
        with emission of any source.
    """
    itot = int(case.config["grid"]["itot"])
    jtot = int(case.config["grid"]["jtot"])
    xsize = float(case.config["grid"]["xsize"])
    ysize = float(case.config["grid"]["ysize"])
    zsize = float(case.config["grid"]["zsize"])
    x = (np.arange(itot) + 0.5) * xsize / itot
    y = (np.arange(jtot) + 0.5) * ysize / jtot

    z_input = cast(xr.DataArray, io.open_initial_cond(case)["/z"]).values
    grid = microhhpy.spatial.calc_vertical_grid_2nd(z_input.astype(float), zsize)
    z = np.asarray(grid["z"], dtype=float)
    dz = np.asarray(grid["dz"], dtype=float)
    rho = reference_density(case)

    nsources = positions["x0"].size
    for name, size in (("x0", xsize), ("y0", ysize), ("z0", zsize)):
        outside = (positions[name] < 0) | (positions[name] > size)
        if np.any(outside):
            raise ValueError(
                f"'{name}' of source(s) {np.flatnonzero(outside).tolist()} lies "
                f"outside the domain [0, {size}] m."
            )

    shapes = []
    for i in range(nsources):
        emission = microhhpy.chem.Emission_input(["s"], [0], x, y, z, dz, rho)
        if sigmas is None:
            emission.add_point(
                field="s",
                strength=1.0,
                time=0,
                x0=positions["x0"][i],
                y0=positions["y0"][i],
                z0=positions["z0"][i],
                sw_vmr=False,
            )
        else:
            emission.add_gaussian(
                field="s",
                strength=1.0,
                time=0,
                x0=positions["x0"][i],
                y0=positions["y0"][i],
                z0=positions["z0"][i],
                sigma_x=sigmas["sigma_x"][i],
                sigma_y=sigmas["sigma_y"][i],
                sigma_z=sigmas["sigma_z"][i],
                sw_vmr=False,
            )
        emission.clip()
        shape = np.asarray(emission.data["s"][0])
        if shape.size == 0 or not np.all(np.isfinite(shape)):
            raise ValueError(
                f"Source {i} has no emission on the grid; check its sigma_z and height."
            )
        shapes.append(shape)

    ktot = max(shape.shape[0] for shape in shapes)
    padded = np.zeros((nsources, ktot, jtot, itot))
    for i, shape in enumerate(shapes):
        padded[i, : shape.shape[0]] = shape
    return padded


def _link_or_copy(source: Path, target: Path) -> None:
    """Hard-link ``target`` to ``source``, or copy it where links fail."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _write_metadata(
    path: Path,
    tracers: list[str],
    positions: dict[str, np.ndarray],
    sigmas: Optional[dict[str, np.ndarray]],
    load_times: np.ndarray,
    load_strengths: np.ndarray,
) -> None:
    """Write the source description read by post-processing."""
    nsources = len(tracers)
    widths = sigmas or {
        name: np.full(nsources, np.nan) for name in ("sigma_x", "sigma_y", "sigma_z")
    }
    metres = {"units": "m"}
    data = {
        "tracer": ("source", np.array(tracers, dtype=object)),
        "source_x0": ("source", positions["x0"], metres),
        "source_y0": ("source", positions["y0"], metres),
        "source_z0": ("source", positions["z0"], metres),
        **{name: ("source", values, metres) for name, values in widths.items()},
        "strength": (
            ("source", "time_source"),
            load_strengths,
            {"units": "kg s-1", "long_name": "emission at the load times"},
        ),
    }
    coords = {
        "source": np.arange(nsources),
        "time_source": ("time_source", load_times, {"units": "s"}),
    }
    xr.Dataset(data, coords=coords).to_netcdf(path)
