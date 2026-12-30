"""Build MicroHH 3D emission input (``swsource=3d``) for sources of tracers.

With ``[source] swsource=3d`` MicroHH adds the field in
``<tracer>_emission.<time>`` to the tendency of ``<tracer>``. The field holds
the lowest ``[source] ktot`` levels and is in [kg kg-1 s-1]. With
``[source] swtimedep`` MicroHH loads the fields at every multiple of
``[source] loadtime`` and interpolates linearly between them (``source_3d.cxx``).

A source is a Gaussian blob, made with :class:`microhhpy.chem.Emission_input`,
or a box of grid cells. Both are normalised with the base-state density, so the
density here must be the one MicroHH computes from the initial profiles.

The blob has the shape MicroHH gives its own Gaussian sources
(``source_gaussian.cxx``), ``exp(-(x - x0)^2 / sigma_x^2)`` and likewise in y and z.
There is no factor 1/2, so ``sigma_*`` is sqrt(2) times the standard deviation.
"""

import logging
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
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
    cells: Optional[Sequence[Sequence[int]]] = None,
) -> dict[str, dict[str, object]]:
    """Write the 3D emission fields of sources of passive tracers.

    Every source is a Gaussian blob, or a box of grid cells (``cells``) when no
    ``sigma_*`` is given. Each source emits exactly its strength, also on a
    stretched vertical grid. Load times with identical strengths share one file
    through hard links, so a release that switches on and off needs only a few
    files.
    The fields are made for one tracer at a time and stored as sparse files, in
    which rows without emission take no space.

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
        sigma_x: Width of each Gaussian blob in x [m], sqrt(2) times its
            standard deviation.
        sigma_y: Width of each Gaussian blob in y [m], sqrt(2) times its
            standard deviation.
        sigma_z: Width of each Gaussian blob in z [m], sqrt(2) times its
            standard deviation.
        loadtime: Interval between the emission fields [s]. Required when the
            strengths change in time; None writes one constant field.
        dtype: Floating-point precision of the MicroHH build.
        overwrite: Replace existing emission and metadata files of the tracers.
        cells: Number of cells in x, y and z of each source without ``sigma_*``,
            e.g. ``[(1, 1, 1), (1, 5, 1), (2, 2, 3)]`` for three sources. By
            default, one cell. The box is made of the cells whose middle is
            nearest to the position, and moved into the domain at its edges, so
            a box of several levels near the ground starts at the lowest level.
            Every m3 of a box emits the same [kg m-3 s-1]: a thick level emits
            more than a thin one.

    Returns:
        ``{"source": {...}}`` settings for :meth:`init.Case.modify_ini`. They
        switch to ``swsource=3d`` and remove the Gaussian-only settings.

    Raises:
        ValueError: If the inputs have inconsistent lengths, a strength
            changes in time without ``loadtime``, the strength units are not
            [kg s-1], a source lies outside the domain, or ``cells`` is not
            three whole numbers per source, larger than the grid or combined
            with ``sigma_*``.
        FileExistsError: If emission or metadata files exist and
            ``overwrite`` is False.
    """
    source_input = _source_input(
        case,
        tracers,
        (x0, y0, z0),
        strengths,
        (sigma_x, sigma_y, sigma_z),
        loadtime,
        cells,
    )
    tracers = source_input.tracers
    load_times = source_input.load_times
    load_strengths = source_input.load_strengths

    grid = _emission_grid(case)
    _check_positions(grid, source_input.positions)
    boxes = _source_boxes(grid, source_input)
    ktot = _emission_levels(grid, source_input, boxes)

    directory = Path(case.directory)
    metadata_path = sources.source_3d_file_path(case)
    _prepare_output(directory, sorted(set(tracers)), metadata_path, overwrite)

    iotimeprec = case.config.get("time", "iotimeprec", 0) or 0
    for tracer in dict.fromkeys(tracers):
        members = [i for i, name in enumerate(tracers) if name == tracer]
        shapes = [_source_shape(grid, i, source_input, boxes, ktot) for i in members]
        written: dict[tuple[float, ...], Path] = {}
        for t, time in enumerate(load_times):
            path = directory / f"{tracer}_emission.{int(time / 10**iotimeprec):07d}"
            key = tuple(float(load_strengths[i, t]) for i in members)
            if key in written:
                _link_or_copy(written[key], path)
                continue
            field = key[0] * shapes[0]
            for strength, shape in zip(key[1:], shapes[1:]):
                field += strength * shape
            _write_sparse(path, field.astype(dtype))
            written[key] = path
        logger.info(
            "Wrote %d emission fields for %s (%d distinct) to %s.",
            load_times.size,
            tracer,
            len(written),
            directory,
        )

    _write_metadata(metadata_path, grid, source_input, boxes)

    settings: dict[str, object] = {
        **dict.fromkeys(_GAUSSIAN_ONLY_KEYS),
        "swsource": "3d",
        "sourcelist": list(dict.fromkeys(tracers)),
        "ktot": ktot,
        "swtimedep": loadtime is not None,
        "loadtime": loadtime,
    }
    return {"source": settings}


def write_source_metadata(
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
    overwrite: bool = False,
    cells: Optional[Sequence[Sequence[int]]] = None,
) -> Path:
    """Write only the metadata file of 3D sources, without emission fields.

    For a case whose emission fields exist already or are written by other code.
    :func:`create_3d_emission` writes this file itself. The fields are not
    compared with the description.

    Args:
        case: :class:`init.Case` as for :func:`create_3d_emission`.
        tracers: Tracer emitted by each source.
        x0: x-position of each source in the LES frame [m].
        y0: y-position of each source in the LES frame [m].
        z0: Height of each source [m].
        strengths: Emission of each source [kg s-1], constant or as a dataset.
        sigma_x: Width of each Gaussian blob in x [m], sqrt(2) times its
            standard deviation.
        sigma_y: Width of each Gaussian blob in y [m], sqrt(2) times its
            standard deviation.
        sigma_z: Width of each Gaussian blob in z [m], sqrt(2) times its
            standard deviation.
        loadtime: Interval between the emission fields [s], or None for
            constant emission.
        overwrite: Replace an existing metadata file.
        cells: Number of cells in x, y and z of each source without ``sigma_*``.
            By default, one cell.

    Returns:
        Path of the file, :func:`sources.source_3d_file_path`.

    Raises:
        ValueError: If the input is invalid, as for :func:`create_3d_emission`.
        FileExistsError: If the file exists and ``overwrite`` is False.
    """
    source_input = _source_input(
        case,
        tracers,
        (x0, y0, z0),
        strengths,
        (sigma_x, sigma_y, sigma_z),
        loadtime,
        cells,
    )
    grid = _emission_grid(case)
    _check_positions(grid, source_input.positions)
    boxes = _source_boxes(grid, source_input)

    path = sources.source_3d_file_path(case)
    _prepare_output(Path(case.directory), [], path, overwrite)
    _write_metadata(path, grid, source_input, boxes)
    return path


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


@dataclass(frozen=True)
class _SourceInput:
    """Checked description of the sources of a case.

    Attributes:
        tracers: Tracer emitted by each source.
        positions: ``x0``, ``y0`` and ``z0`` of the sources [m].
        sigmas: ``sigma_x``, ``sigma_y`` and ``sigma_z`` of the Gaussian blobs
            [m], or None for sources on boxes of cells.
        cells: Number of cells in x, y and z as ``(source, 3)``, or None for
            Gaussian blobs.
        load_times: Times of the emission fields [s].
        load_strengths: Emission at these times [kg s-1] as ``(source, time)``.
    """

    tracers: list[str]
    positions: dict[str, np.ndarray]
    sigmas: Optional[dict[str, np.ndarray]]
    cells: Optional[np.ndarray]
    load_times: np.ndarray
    load_strengths: np.ndarray


def _source_input(
    case: init.Case,
    tracers: Sequence[str],
    position: tuple[Sequence[float], Sequence[float], Sequence[float]],
    strengths: Union[xr.Dataset, Sequence[float]],
    sigma: tuple[
        Optional[Sequence[float]], Optional[Sequence[float]], Optional[Sequence[float]]
    ],
    loadtime: Optional[int],
    cells: Optional[Sequence[Sequence[int]]],
) -> _SourceInput:
    """Check the arguments of :func:`create_3d_emission` that describe sources."""
    names = [str(tracer) for tracer in tracers]
    nsources = len(names)
    positions = {
        name: _per_source(name, values, nsources)
        for name, values in zip(("x0", "y0", "z0"), position)
    }
    sigmas = _sigmas(*sigma, nsources)
    if sigmas is not None and cells is not None:
        raise ValueError("Give either 'cells' or the sigma values, not both.")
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

    return _SourceInput(
        tracers=names,
        positions=positions,
        sigmas=sigmas,
        cells=_cells(cells, nsources) if sigmas is None else None,
        load_times=load_times,
        load_strengths=load_strengths,
    )


def _cells(cells: Optional[Sequence[Sequence[int]]], nsources: int) -> np.ndarray:
    """Return the number of cells in x, y and z of each source, by default one."""
    if cells is None:
        return np.ones((nsources, 3), dtype=int)
    try:
        array = np.asarray(cells, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "'cells' needs the number of cells in x, y and z of every source."
        ) from error
    if array.shape != (nsources, 3):
        raise ValueError(
            "'cells' needs the number of cells in x, y and z of every source, i.e. "
            f"the shape ({nsources}, 3), but has the shape {array.shape}."
        )
    if not np.all((array >= 1) & (array == np.round(array))):
        raise ValueError("'cells' has to hold whole numbers, 1 or more.")
    return array.astype(int)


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
    """Return the blob widths, or None for sources on boxes of cells."""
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


@dataclass(frozen=True)
class _EmissionGrid:
    """Grid and base state on which the emission is normalised.

    Attributes:
        x: Cell centres in the x-direction [m].
        y: Cell centres in the y-direction [m].
        z: Full levels [m].
        dz: Thickness of the levels [m].
        edges: Cell edges in x, y and z [m], one more than there are cells.
        rho: Base-state density on the full levels [kg m-3].
        size: Domain size in x, y and z [m].
    """

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    dz: np.ndarray
    edges: tuple[np.ndarray, np.ndarray, np.ndarray]
    rho: np.ndarray
    size: tuple[float, float, float]


def _emission_grid(case: init.Case) -> _EmissionGrid:
    """Return the grid and the base state of a case."""
    itot = int(case.config["grid"]["itot"])
    jtot = int(case.config["grid"]["jtot"])
    xsize = float(case.config["grid"]["xsize"])
    ysize = float(case.config["grid"]["ysize"])
    zsize = float(case.config["grid"]["zsize"])

    z_input = cast(xr.DataArray, io.open_initial_cond(case)["/z"]).values
    grid = microhhpy.spatial.calc_vertical_grid_2nd(z_input.astype(float), zsize)
    return _EmissionGrid(
        x=(np.arange(itot) + 0.5) * xsize / itot,
        y=(np.arange(jtot) + 0.5) * ysize / jtot,
        z=np.asarray(grid["z"], dtype=float),
        dz=np.asarray(grid["dz"], dtype=float),
        edges=(
            np.arange(itot + 1) * xsize / itot,
            np.arange(jtot + 1) * ysize / jtot,
            np.asarray(grid["zh"], dtype=float),
        ),
        rho=reference_density(case),
        size=(xsize, ysize, zsize),
    )


def _check_positions(grid: _EmissionGrid, positions: dict[str, np.ndarray]) -> None:
    """Raise a ValueError if a source lies outside the domain."""
    for name, size in zip(("x0", "y0", "z0"), grid.size):
        outside = (positions[name] < 0) | (positions[name] > size)
        if np.any(outside):
            raise ValueError(
                f"'{name}' of source(s) {np.flatnonzero(outside).tolist()} lies "
                f"outside the domain [0, {size}] m."
            )


def _source_boxes(
    grid: _EmissionGrid, source_input: _SourceInput
) -> list[tuple[slice, slice, slice]]:
    """Return the cells in x, y and z of every source, empty for Gaussian blobs.

    Raises:
        ValueError: If a source has more cells than the grid.
    """
    if source_input.cells is None:
        return []
    axes = (("x", grid.x), ("y", grid.y), ("z", grid.z))
    boxes = []
    for source, counts in enumerate(source_input.cells):
        ranges = [
            _nearest_cells(
                axis, float(source_input.positions[f"{axis}0"][source]), centres, count
            )
            for (axis, centres), count in zip(axes, counts.tolist())
        ]
        boxes.append((ranges[0], ranges[1], ranges[2]))
    return boxes


def _nearest_cells(
    axis: str, position: float, centres: np.ndarray, count: int
) -> slice:
    """Return the ``count`` neighbouring cells whose middle is nearest a position."""
    if count > centres.size:
        raise ValueError(
            f"A source of {count} cells in {axis} is larger than the grid "
            f"({centres.size} cells)."
        )
    middles = 0.5 * (centres[: centres.size - count + 1] + centres[count - 1 :])
    first = int(np.abs(middles - position).argmin())
    return slice(first, first + count)


def _emission_levels(
    grid: _EmissionGrid,
    source_input: _SourceInput,
    boxes: list[tuple[slice, slice, slice]],
) -> int:
    """Return the number of levels up to the highest one with emission.

    A Gaussian blob ends 4 sigma_z from its centre, as in
    :meth:`microhhpy.chem.Emission_input.add_gaussian`.

    Raises:
        ValueError: If a Gaussian blob lies between two levels.
    """
    if source_input.sigmas is None:
        return max(levels.stop for _, _, levels in boxes)

    highest = 0
    for i, (height, sigma_z) in enumerate(
        zip(source_input.positions["z0"], source_input.sigmas["sigma_z"])
    ):
        levels = np.flatnonzero(
            (grid.z > height - 4 * sigma_z) & (grid.z < height + 4 * sigma_z)
        )
        if levels.size == 0:
            raise ValueError(_no_emission_message(i))
        highest = max(highest, int(levels[-1]))
    return highest + 1


def _no_emission_message(source: int) -> str:
    """Return the error message for a source without emission on the grid."""
    return f"Source {source} has no emission on the grid; check its sigma_z and height."


def _source_shape(
    grid: _EmissionGrid,
    source: int,
    source_input: _SourceInput,
    boxes: list[tuple[slice, slice, slice]],
    ktot: int,
) -> np.ndarray:
    """Return the emission field of one source for 1 kg s-1 [kg kg-1 s-1].

    Args:
        grid: Grid and base state.
        source: Index of the source.
        source_input: Description of all sources.
        boxes: Cells of all sources, or empty for Gaussian blobs.
        ktot: Number of levels of the field.

    Returns:
        Array ``(ktot, jtot, itot)``.
    """
    sigmas = source_input.sigmas
    if sigmas is None:
        box = boxes[source]
        volume = np.prod([high - low for low, high in _box_bounds(grid, box)])
        columns, rows, levels = box
        shape = np.zeros((ktot, grid.y.size, grid.x.size))
        shape[levels, rows, columns] = 1.0 / (volume * grid.rho[levels, None, None])
        return shape

    emission = microhhpy.chem.Emission_input(
        ["s"], [0], grid.x, grid.y, grid.z[:ktot], grid.dz[:ktot], grid.rho[:ktot]
    )
    x0, y0, z0 = (
        float(source_input.positions[name][source]) for name in ("x0", "y0", "z0")
    )
    emission.add_gaussian(
        field="s",
        strength=1.0,
        time=0,
        x0=x0,
        y0=y0,
        z0=z0,
        sigma_x=sigmas["sigma_x"][source],
        sigma_y=sigmas["sigma_y"][source],
        sigma_z=sigmas["sigma_z"][source],
        sw_vmr=False,
    )
    shape = np.asarray(emission.data["s"][0])
    if not np.all(np.isfinite(shape)) or not shape.any():
        raise ValueError(_no_emission_message(source))
    return shape


def _box_bounds(
    grid: _EmissionGrid, box: tuple[slice, slice, slice]
) -> list[tuple[float, float]]:
    """Return the lower and upper edge of a box in x, y and z [m]."""
    return [
        (float(edges[cells.start]), float(edges[cells.stop]))
        for edges, cells in zip(grid.edges, box)
    ]


def _write_sparse(path: Path, field: np.ndarray) -> None:
    """Write an array as a raw file in which rows of zeros take no disk space."""
    rows = np.ascontiguousarray(field).reshape(-1, field.shape[-1])
    row_bytes = rows.shape[1] * rows.itemsize
    with path.open("wb") as file:
        file.truncate(rows.nbytes)
        for row in np.flatnonzero(rows.any(axis=1)):
            file.seek(int(row) * row_bytes)
            file.write(rows[row].tobytes())


def _link_or_copy(source: Path, target: Path) -> None:
    """Hard-link ``target`` to ``source``, or copy it where links fail."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _write_metadata(
    path: Path,
    grid: _EmissionGrid,
    source_input: _SourceInput,
    boxes: list[tuple[slice, slice, slice]],
) -> None:
    """Write the source description read by post-processing.

    A Gaussian blob is described by ``sigma_*``. A box of cells has NaN there,
    and ``cells_*`` and ``bounds_*`` instead: the bounds are the edges of the
    cells that emit, which can differ from the given position.
    """
    nsources = len(source_input.tracers)
    widths = source_input.sigmas or {
        name: np.full(nsources, np.nan) for name in ("sigma_x", "sigma_y", "sigma_z")
    }
    metres = {"units": "m"}
    dataset = xr.Dataset(
        {
            "tracer": ("source", np.array(source_input.tracers, dtype=object)),
            "source_x0": ("source", source_input.positions["x0"], metres),
            "source_y0": ("source", source_input.positions["y0"], metres),
            "source_z0": ("source", source_input.positions["z0"], metres),
            **{name: ("source", values, metres) for name, values in widths.items()},
            "strength": (
                ("source", "time_source"),
                source_input.load_strengths,
                {"units": "kg s-1", "long_name": "emission at the load times"},
            ),
        },
        coords={
            "source": np.arange(nsources),
            "time_source": ("time_source", source_input.load_times, {"units": "s"}),
        },
    )
    if source_input.cells is not None:
        bounds = np.array([_box_bounds(grid, box) for box in boxes])
        for i, axis in enumerate("xyz"):
            dataset[f"cells_{axis}"] = (
                "source",
                source_input.cells[:, i],
                {"long_name": f"number of cells in {axis} in which the source emits"},
            )
            dataset[f"bounds_{axis}"] = (
                ("source", "bounds"),
                bounds[:, i],
                {
                    "units": "m",
                    "long_name": f"lower and upper edge of the source in {axis}",
                },
            )
    dataset.to_netcdf(path)
