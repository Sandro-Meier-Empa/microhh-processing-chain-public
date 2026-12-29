"""Nest a MicroHH run with open lateral boundaries in a coarser run.

The outer run writes its flow at the edges of a box (``[subdomain]``). The inner
run covers the box on a finer horizontal grid, starts from the interpolated state
of the outer run and reads the edges as lateral boundary conditions
(``[boundary_lateral]``). The outer run does not see the inner run. Both share the
vertical grid.

The steps, for an outer run that has written a restart at the time ``t0`` at which
the nesting starts:

1. Add :func:`outer_settings` to the ``.ini`` file of the outer run and continue it
   from ``t0``, so that it writes the boundary files.
2. Create the inner case from the outer one (``method="rerun"``) and add
   :func:`inner_settings`. Every setting that has to agree with the outer run is
   taken from the outer ``.ini`` file.
3. Stage the inner case, write its first state with :func:`write_inner_state` and
   link the boundary files with :func:`link_boundary_files`.

Needs a MicroHH version with ``[subdomain]`` and ``[boundary_lateral]``.
"""

import logging
import math
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import microhh_processing_chain.initialisation as init
from microhh_processing_chain.namelist import NamelistValue
from microhh_processing_chain.preprocessing import get_restart_time_str

logger = logging.getLogger(__name__)

EDGES = ("west", "east", "south", "north")

# Ghost cells of the second-order grid, which every open boundary run uses.
_N_GHOST = 3

# Levels that are interpolated at a time, to limit the memory.
_LEVELS = 32

# Files with the time of a restart that hold no horizontal field on the model grid.
_COPIED_FIELDS = ("time", "thermo_basestate")
_IGNORED_PREFIXES = ("lbc_", "w_top")
_IGNORED_SUFFIXES = ("_emission", "_buffer", "_buffer_out")


@dataclass(frozen=True)
class Subdomain:
    """Box of an inner run in the domain of its outer run.

    Attributes:
        xstart: Western edge in the outer domain [m].
        ystart: Southern edge in the outer domain [m].
        xsize: Size in the x-direction [m].
        ysize: Size in the y-direction [m].
        grid_ratio: Outer divided by inner grid spacing [-], a whole number.
    """

    xstart: float
    ystart: float
    xsize: float
    ysize: float
    grid_ratio: int = 2

    @property
    def xend(self) -> float:
        """Eastern edge in the outer domain [m]."""
        return self.xstart + self.xsize

    @property
    def yend(self) -> float:
        """Northern edge in the outer domain [m]."""
        return self.ystart + self.ysize

    def to_inner(self, x: float, y: float) -> tuple[float, float]:
        """Return a position of the outer domain in the frame of the inner run [m]."""
        return x - self.xstart, y - self.ystart


def centre_subdomain(
    outer: init.Case, xsize: float, ysize: float, grid_ratio: int = 2
) -> Subdomain:
    """Return a box in the middle of the outer domain.

    Args:
        outer: Case of the outer run.
        xsize: Size of the box in the x-direction [m].
        ysize: Size of the box in the y-direction [m].
        grid_ratio: Outer divided by inner grid spacing [-].

    Returns:
        The box, moved to the nearest cell edges of the outer grid towards the
        south-west.

    Raises:
        ValueError: If the box does not fit, see :func:`outer_settings`.
    """
    grid = outer.config["grid"]
    dx, dy = outer.grid_spacing()
    subdomain = Subdomain(
        xstart=math.floor(0.5 * (float(grid["xsize"]) - xsize) / dx + 1e-6) * dx,
        ystart=math.floor(0.5 * (float(grid["ysize"]) - ysize) / dy + 1e-6) * dy,
        xsize=xsize,
        ysize=ysize,
        grid_ratio=grid_ratio,
    )
    _check_subdomain(outer, subdomain)
    return subdomain


def read_subdomain(outer: init.Case) -> Subdomain:
    """Return the box for which an outer run writes boundary files.

    Args:
        outer: Case with the settings of :func:`outer_settings`.

    Raises:
        ValueError: If the case writes no boundary files, or refines the vertical
            grid, which this module does not support.
    """
    settings = _subdomain_group(outer)
    xstart, ystart = float(settings["xstart"]), float(settings["ystart"])
    return Subdomain(
        xstart=xstart,
        ystart=ystart,
        xsize=float(settings["xend"]) - xstart,
        ysize=float(settings["yend"]) - ystart,
        grid_ratio=int(settings["grid_ratio_ij"]),
    )


def outer_settings(
    outer: init.Case, subdomain: Subdomain, interval: int, n_sponge: int = 3
) -> dict[str, dict[str, object]]:
    """Return the settings with which the outer run writes the boundary files.

    MicroHH then writes ``lbc_<field>_<edge>_out.<time>`` for the velocities and
    every prognostic scalar at each multiple of ``interval``. The flow should not
    cross many inner cells in one interval, because the inner run interpolates
    linearly between the files.

    Args:
        outer: Case of the outer run.
        subdomain: Box of the inner run.
        interval: Interval of the boundary files [s].
        n_sponge: Width of the sponge at the edges of the inner run, in its cells.
            The boundary files cover the sponge.

    Returns:
        ``{"subdomain": {...}}`` for :meth:`init.Case.modify_ini`.

    Raises:
        ValueError: If the edges of the box are not on cell edges of the outer
            grid, or the box and the ghost cells around it are not inside the
            outer domain. Also if ``interval`` is not a positive whole number.
    """
    _check_subdomain(outer, subdomain)
    if interval != int(interval) or interval <= 0:
        raise ValueError(
            f"The interval has to be a positive number of whole seconds, not "
            f"{interval}."
        )
    return {
        "subdomain": {
            "sw_subdomain": True,
            "xstart": subdomain.xstart,
            "xend": subdomain.xend,
            "ystart": subdomain.ystart,
            "yend": subdomain.yend,
            "grid_ratio_ij": subdomain.grid_ratio,
            "grid_ratio_k": 1,
            "n_ghost": _N_GHOST,
            "n_sponge": n_sponge,
            "savetime_bcs": int(interval),
            "sw_save_wtop": False,
            "sw_save_buffer": False,
        }
    }


def inner_settings(
    outer: init.Case, tau_sponge: float = 10.0, n_filter: int = 16
) -> dict[str, dict[str, object]]:
    """Return the grid and the open boundaries of the inner run.

    The box, the interval of the boundary files, the sponge width and the scalars
    are those of the outer ``.ini`` file. The settings also remove the
    ``[subdomain]`` group, which the inner case has inherited from the outer one.

    Scalars that only the inner run has, such as tracers, are not in the boundary
    files. Add them to ``[boundary] scalar_outflow``: their lateral boundaries are
    periodic otherwise.

    Args:
        outer: Case of the outer run with the settings of :func:`outer_settings`.
        tau_sponge: Time scale of the nudging in the sponge at the edges [s].
        n_filter: Width of the outflow filter in cells. The filter damps the
            2 dx noise that centred advection creates where the flow leaves the
            box. Its strength is ``0.3 / cflmax``. Zero switches it off.

    Returns:
        Settings for :meth:`init.Case.modify_ini`.

    Raises:
        ValueError: If the outer case writes no boundary files.
    """
    settings = _subdomain_group(outer)
    subdomain = read_subdomain(outer)
    dx, dy = outer.grid_spacing()

    lateral: dict[str, object] = {
        "sw_openbc": True,
        "sw_openbc_uv": True,
        "sw_openbc_w": True,
        "sw_neumann_w": False,
        "slist": _boundary_scalars(outer),
        "sw_timedep": True,
        "loadfreq": int(settings["savetime_bcs"]),
        "sw_sponge": True,
        "n_sponge": int(settings["n_sponge"]),
        "tau_sponge": tau_sponge,
        "sw_recycle": False,
    }
    if n_filter > 0:
        cflmax = float(outer.config.get("advec", "cflmax", 1.0))
        lateral["n_filter"] = n_filter
        lateral["c_filter"] = round(0.3 / cflmax, 3)

    return {
        "subdomain": {**dict.fromkeys(settings)},
        "grid": {
            "itot": round(subdomain.xsize / dx * subdomain.grid_ratio),
            "jtot": round(subdomain.ysize / dy * subdomain.grid_ratio),
            "xsize": subdomain.xsize,
            "ysize": subdomain.ysize,
        },
        "pres": {"sw_openbc": True},
        "boundary_lateral": lateral,
    }


def write_inner_state(inner: init.Case, outer: init.Case, time: float) -> list[Path]:
    """Write the state of the outer run at ``time`` onto the grid of the inner run.

    Every restart field ``<field>.<time>`` of the outer run is interpolated
    bilinearly onto the box: the 3D fields and the fields of the surface and the
    soil. Fine scales that the outer grid lacks develop in the inner run, behind
    its inflow edges.

    The inner run still needs the ``init`` phase of MicroHH, which creates its grid
    files and writes initial fields at time 0. Use :data:`RunMode.RUN`. Scalars that
    only the inner run has get their fields from
    :func:`preprocessing.write_zero_restart_fields`.

    Args:
        inner: Case of the inner run with the settings of :func:`inner_settings`.
        outer: Case of the outer run.
        time: Model time of the restart, at which the inner run starts [s].

    Returns:
        The interpolated files.

    Raises:
        ValueError: If ``time`` is not later than 0, or not the start time of the
            inner run, if the vertical grids differ, or if a file does not have
            the size of a field on the outer grid.
        FileNotFoundError: If the outer run has no restart at ``time``.
    """
    if time <= 0:
        raise ValueError(
            "The inner run has to start after 0 s: MicroHH writes its initial fields "
            "at 0 s, over the state of the outer run."
        )
    start_time = float(inner.config["time"]["starttime"])
    if start_time != time:
        raise ValueError(
            f"The start time of the inner run ({start_time:g} s) is not the time of "
            f"the state ({time:g} s)."
        )
    _check_vertical_grid(inner, outer)

    subdomain = read_subdomain(outer)
    source, target = Path(outer.directory), Path(inner.directory)
    timestr = get_restart_time_str(outer, time)
    grid = outer.config["grid"]
    itot, jtot, ktot = (int(grid[key]) for key in ("itot", "jtot", "ktot"))
    spacing = outer.grid_spacing()

    reference = source / f"u.{timestr}"
    if not reference.is_file():
        raise FileNotFoundError(f"The outer run has no restart at {time:g} s.")
    itemsize, remainder = divmod(reference.stat().st_size, itot * jtot * ktot)
    if remainder or itemsize not in (4, 8):
        raise ValueError(f"{reference} does not have the size of the outer grid.")
    dtype = np.dtype(f"f{itemsize}")

    written = []
    for path in sorted(source.glob(f"*.{timestr}")):
        name = path.name.removesuffix(f".{timestr}")
        # Cross-sections end in the same time, but have more dots in their name.
        if (
            "." in name
            or name.startswith(_IGNORED_PREFIXES)
            or name.endswith(_IGNORED_SUFFIXES)
        ):
            continue
        if name in _COPIED_FIELDS:
            shutil.copyfile(path, target / path.name)
            continue
        levels, remainder = divmod(path.stat().st_size, itot * jtot * itemsize)
        if remainder or levels == 0:
            raise ValueError(f"{path} does not hold a field on the outer grid.")

        field = np.memmap(path, dtype=dtype, mode="r", shape=(levels, jtot, itot))
        with (target / path.name).open("wb") as file:
            for start in range(0, levels, _LEVELS):
                _interpolate(
                    field[start : start + _LEVELS], name, subdomain, spacing
                ).tofile(file)
        written.append(target / path.name)
        logger.info("Interpolated %s onto the grid of %s.", path, inner.full_name)
    return written


def find_missing_boundary_files(inner: init.Case, outer: init.Case) -> list[str]:
    """Return the boundary files the inner run needs and the outer run lacks.

    A file also counts as missing if it does not have the size the inner run
    expects, as after an outer run that was killed while writing.

    Args:
        inner: Case of the inner run with the settings of :func:`inner_settings`.
        outer: Case of the outer run.

    Returns:
        Names of the files in the outer directory. Empty if the inner run can go
        from its start to its end time.
    """
    sizes = _boundary_file_cells(inner)
    missing = []
    for name, timestr in _boundary_files(inner):
        path = Path(outer.directory) / f"{name}_out.{timestr}"
        size = path.stat().st_size if path.is_file() else 0
        if size not in (4 * sizes[name], 8 * sizes[name]):
            missing.append(path.name)
    return missing


def link_boundary_files(inner: init.Case, outer: init.Case) -> int:
    """Link the boundary files of the outer run under the names the inner run reads.

    ``lbc_<field>_<edge>_out.<time>`` of the outer run becomes
    ``lbc_<field>_<edge>.<time>`` in the inner directory. The links are hard links,
    which take no space or file quota, or symbolic links on another file system.
    Files that are linked already are left alone, so the function can be called
    again after the end time of both runs has been extended.

    Args:
        inner: Case of the inner run with the settings of :func:`inner_settings`.
        outer: Case of the outer run.

    Returns:
        Number of boundary files between the start and end time of the inner run.

    Raises:
        FileNotFoundError: If boundary files are missing or incomplete. No file is
            linked then.
        FileExistsError: If the inner directory holds another file of that name.
    """
    missing = find_missing_boundary_files(inner, outer)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} boundary files in {outer.directory} are missing or "
            f"incomplete, from {missing[0]} to {missing[-1]}. The outer run has to "
            "reach the end time of the inner run."
        )

    files = _boundary_files(inner)
    for name, timestr in files:
        source = Path(outer.directory) / f"{name}_out.{timestr}"
        link = Path(inner.directory) / f"{name}.{timestr}"
        if link.exists() or link.is_symlink():
            if link.exists() and link.samefile(source):
                continue
            raise FileExistsError(f"{link} exists and is not a link to {source}.")
        try:
            os.link(source, link)
        except OSError:
            link.symlink_to(source.resolve())
    logger.info("Linked %d boundary files to %s.", len(files), inner.directory)
    return len(files)


def _subdomain_group(outer: init.Case) -> dict[str, NamelistValue]:
    """Return the ``[subdomain]`` group of an outer case, or raise a ValueError."""
    if not outer.config_bool("subdomain", "sw_subdomain", False):
        raise ValueError(
            f"{outer.full_name} writes no boundary files. Add the settings of "
            "nesting.outer_settings to its .ini file."
        )
    settings = outer.config["subdomain"]
    if int(settings.get("grid_ratio_k", 1)) != 1:
        raise ValueError("A finer vertical grid of the inner run is not supported.")
    return dict(settings)


def _check_subdomain(outer: init.Case, subdomain: Subdomain) -> None:
    """Raise a ValueError if the box does not fit the outer grid."""
    ratio = subdomain.grid_ratio
    if ratio != int(ratio) or ratio < 1:
        raise ValueError(f"The grid ratio has to be a whole number, not {ratio}.")
    grid = outer.config["grid"]
    dx, dy = outer.grid_spacing()
    for axis, spacing, start, end in (
        ("x", dx, subdomain.xstart, subdomain.xend),
        ("y", dy, subdomain.ystart, subdomain.yend),
    ):
        for value in (start, end):
            cells = value / spacing
            if abs(cells - round(cells)) > 1e-4:
                raise ValueError(
                    f"The box edge at {axis} = {value} m is not on a cell edge of the "
                    f"outer grid, whose spacing is {spacing} m."
                )
        # The boundary files hold the ghost cells of the inner run.
        margin = math.ceil(_N_GHOST / ratio) * spacing
        size = float(grid[f"{axis}size"])
        if end <= start or start < margin - 1e-6 or end > size - margin + 1e-6:
            raise ValueError(
                f"The box from {start} to {end} m in {axis} has to be at least "
                f"{margin} m inside the outer domain [0, {size}] m."
            )


def _check_vertical_grid(inner: init.Case, outer: init.Case) -> None:
    """Raise a ValueError if the runs differ in their vertical grid."""
    for key in ("ktot", "zsize"):
        ours, theirs = inner.config["grid"][key], outer.config["grid"][key]
        if not math.isclose(float(ours), float(theirs)):
            raise ValueError(
                f"[grid] {key} is {ours} in the inner and {theirs} in the outer run; "
                "both have to share the vertical grid."
            )


def _boundary_scalars(outer: init.Case) -> list[str]:
    """Return the scalars for which the outer run writes boundary files."""
    names = outer._config_list("subdomain", "slist")
    return names or sorted(outer._prognostic_scalar_names())


def _boundary_files(inner: init.Case) -> list[tuple[str, str]]:
    """Return the name and time string of the boundary files an inner run reads.

    MicroHH interpolates between the files before and after the current time, and
    reads none after the end time.
    """
    interval = int(inner.config["boundary_lateral"]["loadfreq"])
    first = math.floor(float(inner.config["time"]["starttime"]) / interval)
    last = math.floor(float(inner.config["time"]["endtime"]) / interval)
    fields = ["u", "v", "w", *inner._config_list("boundary_lateral", "slist")]
    return [
        (f"lbc_{field}_{edge}", get_restart_time_str(inner, step * interval))
        for step in range(first, max(last, first + 1) + 1)
        for field in fields
        for edge in EDGES
    ]


def _boundary_file_cells(inner: init.Case) -> dict[str, int]:
    """Return the number of values in the boundary files of an inner run.

    A file covers the ghost cells and the sponge. It has one more column for ``u``
    in the west and one more row for ``v`` in the south.
    """
    grid = inner.config["grid"]
    itot, jtot, ktot = (int(grid[key]) for key in ("itot", "jtot", "ktot"))
    depth = _N_GHOST + int(inner.config["boundary_lateral"]["n_sponge"])
    fields = ["u", "v", "w", *inner._config_list("boundary_lateral", "slist")]
    cells = {}
    for field in fields:
        for edge in EDGES:
            extra = (field, edge) in (("u", "west"), ("v", "south"))
            length = jtot if edge in ("west", "east") else itot
            cells[f"lbc_{field}_{edge}"] = (
                ktot * (length + 2 * _N_GHOST) * (depth + extra)
            )
    return cells


def _interpolate(
    field: np.ndarray, name: str, subdomain: Subdomain, spacing: Sequence[float]
) -> np.ndarray:
    """Interpolate levels of an outer field bilinearly onto the inner grid.

    Args:
        field: Values on the periodic outer grid, of shape (level, y, x).
        name: Name of the field. ``u`` is defined on the western and ``v`` on the
            southern cell faces, all others at the cell centres.
        subdomain: Box of the inner run.
        spacing: Outer grid spacing in x and y [m].
    """
    x_columns, x_low, x_weight = _weights(
        subdomain.xstart,
        subdomain.xsize,
        subdomain.grid_ratio,
        spacing[0],
        field.shape[2],
        on_face=name == "u",
    )
    y_rows, y_low, y_weight = _weights(
        subdomain.ystart,
        subdomain.ysize,
        subdomain.grid_ratio,
        spacing[1],
        field.shape[1],
        on_face=name == "v",
    )
    box = np.take(np.take(field, y_rows, axis=1), x_columns, axis=2)
    wx = x_weight.astype(field.dtype)
    wy = y_weight.astype(field.dtype)[:, None]
    box = (1 - wx) * box[..., x_low] + wx * box[..., x_low + 1]
    result = (1 - wy) * box[:, y_low, :] + wy * box[:, y_low + 1, :]
    return result.astype(field.dtype)


def _weights(
    start: float, size: float, ratio: int, spacing: float, n: int, on_face: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the indices and weights of the interpolation along one axis.

    Returns:
        Indices of the outer points around the box, the position of the lower
        neighbour of each inner point among them, and the weight of its upper
        neighbour.
    """
    offset = 0.0 if on_face else 0.5
    inner_spacing = spacing / ratio
    points = start + (np.arange(round(size / inner_spacing)) + offset) * inner_spacing
    position = (points - offset * spacing) / spacing
    lower = np.floor(position).astype(int)
    needed = np.arange(lower.min(), lower.max() + 2)
    return needed % n, lower - lower.min(), position - lower


__all__ = [
    "EDGES",
    "Subdomain",
    "centre_subdomain",
    "find_missing_boundary_files",
    "inner_settings",
    "link_boundary_files",
    "outer_settings",
    "read_subdomain",
    "write_inner_state",
]
