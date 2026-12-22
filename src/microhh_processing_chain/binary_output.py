#
#  MicroHH
#  Copyright (c) 2011-2024 Chiel van Heerwaarden
#  Copyright (c) 2011-2024 Thijs Heus
#  Copyright (c) 2014-2024 Bart van Stratum
#
#  This file is part of MicroHH
#
#  MicroHH is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  MicroHH is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with MicroHH.  If not, see <http://www.gnu.org/licenses/>.
#
"""Read MicroHH binary output and convert it to NetCDF.

Binary 3D field dumps (``<variable>.<time>``) and cross-sections
(``<variable>.<mode>.<halflevel>.<index>.<time>``) are converted to one NetCDF
file per variable, or per variable and cross-section mode. With ``append``,
the times of a restarted run that are later than the last time in an existing
NetCDF file are added to that file.

Adapted from ``python/microhh_tools.py``, ``python/cross_to_nc.py`` and
``python/3d_to_nc.py`` of MicroHH (https://github.com/microhh/microhh).
"""

import logging
import math
import multiprocessing
import platform
import struct
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, TypeVar, Union

import netCDF4
import numpy as np

from microhh_processing_chain.enums import Precision
from microhh_processing_chain.namelist import Namelist

logger = logging.getLogger(__name__)

CROSS_MODES = ("xy", "xz", "yz")

# Dimension along which the cross-sections of a mode are sliced.
CROSS_SLICED_DIM = {"xy": "z", "xz": "y", "yz": "x"}

# 3D field variables located on the vertical half levels.
HALF_LEVEL_VARIABLES = ("w", "lflx", "sflx")

# Largest chunk of a 3D field in the NetCDF files, as levels and cells in y and x.
# A field is read and written in slabs as deep as its chunks, so that a worker
# never holds a whole field and no chunk is compressed twice.
FIELD_CHUNK_LEVELS = 32
FIELD_CHUNK_CELLS = 256

_ConfigT = TypeVar("_ConfigT")


def cross_dim_names(halflevel: str, at_surface: bool = False) -> tuple[str, ...]:
    """Return the dimension names of a cross-section, staggering included.

    Args:
        halflevel: Three-character half-level code from the file name. A
            ``"1"`` puts the variable on the half levels in x, y and z, e.g.
            ``"100"`` for ``u``.
        at_surface: The variable is a surface field without a vertical
            dimension.

    Returns:
        The names in the order ``(z, y, x)``, or ``(y, x)`` for a surface
        field.
    """
    x = "xh" if halflevel[0] == "1" else "x"
    y = "yh" if halflevel[1] == "1" else "y"
    z = "zh" if halflevel[2] == "1" else "z"
    return (y, x) if at_surface else (z, y, x)


def field_dim_names(variable: str) -> tuple[str, str, str]:
    """Return the dimension names ``(z, y, x)`` of a 3D field, staggering included."""
    x = "xh" if variable == "u" else "x"
    y = "yh" if variable == "v" else "y"
    z = "zh" if variable in HALF_LEVEL_VARIABLES else "z"
    return z, y, x


def _switch_on(value: object) -> bool:
    """Return whether a namelist switch is on; MicroHH accepts 1 and true."""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true")
    return value == 1


class Grid:
    """MicroHH grid file (``grid.0000000``).

    The floating-point precision of the run is detected from the file size.

    Args:
        itot: Number of grid points in x.
        jtot: Number of grid points in y.
        ktot: Number of grid points in z.
        order: Spatial order of the run (2 or 4), used for the top half level.
        filename: Path to the grid file.

    Attributes:
        prec: ``"d"`` for double and ``"f"`` for single precision.
        dtype: Numpy dtype of the binary output of the run.
        dim: Coordinates ``x``, ``xh``, ``y``, ``yh``, ``z`` and ``zh`` [m].
    """

    def __init__(
        self,
        itot: int,
        jtot: int,
        ktot: int,
        order: int = 2,
        filename: Union[str, Path] = "grid.0000000",
    ) -> None:
        filename = Path(filename)
        byteorder = "<" if sys.byteorder == "little" else ">"
        word_size = round(filename.stat().st_size / (2 * itot + 2 * jtot + 2 * ktot))
        self.prec = "d" if word_size == 8 else "f"
        self.dtype = np.dtype(f"{byteorder}{self.prec}")

        with filename.open("rb") as f:

            def read(n: int) -> np.ndarray:
                return np.fromfile(f, dtype=self.dtype, count=n).astype(np.float64)

            self.dim: dict[str, np.ndarray] = {}
            self.dim["x"] = read(itot)
            self.dim["xh"] = read(itot)
            self.dim["y"] = read(jtot)
            self.dim["yh"] = read(jtot)
            self.dim["z"] = read(ktot)
            self.dim["zh"] = np.zeros(ktot + 1)
            self.dim["zh"][:-1] = read(ktot)

        z = self.dim["z"]
        if order == 2:
            self.dim["zh"][-1] = 2 * z[-1] - self.dim["zh"][-2]
        elif order == 4:
            self.dim["zh"][-1] = 3.0 / 8.0 * (z[-1] + 2 * z[-2] - 1.0 / 3.0 * z[-3])
        else:
            raise ValueError(f"Order {order} is not supported")


class BinaryReader:
    """Sequential reader for a MicroHH binary field or cross-section file.

    Every :meth:`read` continues where the previous one stopped. The file is
    opened per read, so no handle has to be closed.

    Args:
        grid: Grid of the run, which sets the precision.
        filename: Path to the binary file.

    Raises:
        FileNotFoundError: If ``filename`` does not exist.
    """

    def __init__(self, grid: Grid, filename: Union[str, Path]) -> None:
        self.filename = Path(filename)
        if not self.filename.is_file():
            raise FileNotFoundError(f"Cannot find file {self.filename}")
        self.dtype = grid.dtype
        self._offset = 0

    def read(self, n: int) -> np.ndarray:
        """Read the next ``n`` values.

        Raises:
            EOFError: If fewer than ``n`` values are left in the file.
        """
        arr = np.fromfile(self.filename, dtype=self.dtype, count=n, offset=self._offset)
        if arr.size != n:
            raise EOFError(f"Expected {n} values, got {arr.size}")
        self._offset += arr.nbytes
        return arr


class _NcFileWriter:
    """NetCDF file with one variable and its coordinate variables.

    A dimension given as an empty list is created unlimited and its coordinate
    has to be set by the caller with :meth:`set_coordinate`. The ``time``
    coordinate is never filled.

    With ``append`` and an existing file, the file is opened for appending
    instead. Its variable and coordinates must match the ones a new file would
    get, and new times are written after the ``n_existing`` times it holds.

    Args:
        grid: Grid of the run, used to fill the coordinates.
        filename: Output NetCDF path.
        varname: Name of the data variable.
        dimensions: Dimension names mapped to the grid indices to write.
        precision: Precision of the NetCDF variables, or None for the
            precision of the run.
        compression: Enable zlib compression of the data variable.
        least_significant_digit: Number of decimals of the data variable to
            keep, e.g. 3 for 0.001. The values are rounded before they are
            compressed, which makes the file about 2 to 3 times smaller for
            turbulent fields. None keeps all digits.
        append: Open an existing file for appending.
        chunksizes: Chunk sizes of the data variable in the order of its
            dimensions, or None for the default of the NetCDF library. An
            existing file keeps its chunks.

    Attributes:
        appending: True if an existing file was opened for appending.
        n_existing: Index after the last valid time in the file.
        last_time: Last valid time in the file [s], or None.

    Raises:
        ValueError: If an existing file does not match when appending.
    """

    _ORDERED_DIMS = ("time", "z", "zh", "y", "yh", "x", "xh")

    def __init__(
        self,
        grid: Grid,
        filename: Union[str, Path],
        varname: str,
        dimensions: dict[str, Union[range, list[int]]],
        precision: Optional[Precision] = None,
        compression: bool = True,
        least_significant_digit: Optional[int] = None,
        append: bool = False,
        chunksizes: Optional[tuple[int, ...]] = None,
    ) -> None:
        self.appending = append and Path(filename).is_file()
        self.n_existing = 0
        self.last_time: Optional[float] = None
        if self.appending:
            self.ncfile = netCDF4.Dataset(filename, "a")
            try:
                self._open_existing(grid, filename, varname, dimensions)
            except Exception:
                self.ncfile.close()
                raise
            return

        self.ncfile = netCDF4.Dataset(filename, "w", clobber=True)
        if precision is None:
            nc_type = f"f{grid.dtype.itemsize}"
        elif precision == Precision.SINGLE:
            nc_type = "f4"
        else:
            nc_type = "f8"

        self.dim = {}
        self.dimvar = {}
        for key, value in dimensions.items():
            self.dim[key] = self.ncfile.createDimension(key, len(value))
            self.dimvar[key] = self.ncfile.createVariable(key, nc_type, (key,))
            if key == "time":
                self.dimvar[key].units = "seconds since start"
            else:
                self.dimvar[key][:] = grid.dim[key][list(value)]
                self.dimvar[key].units = "m"

        ordered = tuple(d for d in self._ORDERED_DIMS if d in dimensions)
        self.var = self.ncfile.createVariable(
            varname,
            nc_type,
            ordered,
            zlib=compression,
            chunksizes=chunksizes,
            least_significant_digit=least_significant_digit,
        )

    def _open_existing(
        self,
        grid: Grid,
        filename: Union[str, Path],
        varname: str,
        dimensions: dict[str, Union[range, list[int]]],
    ) -> None:
        """Check an existing file against the expected layout and read its times."""
        if varname not in self.ncfile.variables:
            raise ValueError(f"{filename} has no variable {varname!r} to append to.")

        self.var = self.ncfile.variables[varname]
        ordered = tuple(d for d in self._ORDERED_DIMS if d in dimensions)
        if tuple(self.var.dimensions) != ordered:
            raise ValueError(
                f"{varname} in {filename} has dimensions {self.var.dimensions}, "
                f"but the binary output gives {ordered}."
            )

        self.dim = {key: self.ncfile.dimensions[key] for key in dimensions}
        self.dimvar = {key: self.ncfile.variables[key] for key in dimensions}
        for key, value in dimensions.items():
            # The time and sliced coordinates are checked by their writers.
            if key == "time" or len(value) == 0:
                continue
            self._check_coordinate(key, grid.dim[key][list(value)])

        # A time is written after its data, so a masked time marks a slot whose
        # write failed. New times overwrite such slots at the end of the file.
        times = np.ma.masked_invalid(
            np.ma.asarray(self.dimvar["time"][:], dtype=np.float64)
        )
        valid = np.flatnonzero(~np.ma.getmaskarray(times))
        self.n_existing = int(valid[-1]) + 1 if valid.size else 0
        self.last_time = float(times[valid].max()) if valid.size else None

    def _check_coordinate(self, key: str, values: np.ndarray) -> None:
        """Raise if the coordinate ``key`` in the file differs from ``values``."""
        existing = np.ma.asarray(self.dimvar[key][:], dtype=np.float64)
        if existing.shape != values.shape or not np.allclose(
            existing.filled(np.nan), values, equal_nan=False
        ):
            raise ValueError(
                f"Coordinate {key!r} of {self.ncfile.filepath()} does not match the "
                f"binary output ({existing.size} values in the file, "
                f"{values.size} in the output)."
            )

    def set_coordinate(self, key: str, values: np.ndarray) -> None:
        """Fill a coordinate, or check it when appending to an existing file.

        Args:
            key: Dimension name.
            values: Coordinate values [m].

        Raises:
            ValueError: If the coordinate of an existing file differs.
        """
        if self.appending:
            self._check_coordinate(key, np.asarray(values, dtype=np.float64))
        else:
            self.dimvar[key][:] = values

    def is_new(self, time: float, tolerance: float) -> bool:
        """Return whether ``time`` [s] is later than the last time in the file.

        Args:
            time: Output time [s].
            tolerance: Times within this distance of the last time count as
                the same time [s].
        """
        return self.last_time is None or time > self.last_time + tolerance

    def sync(self) -> None:
        """Flush the file to disk."""
        self.ncfile.sync()

    def close(self) -> None:
        """Close the file."""
        self.ncfile.close()


def get_cross_indices(
    variable: str, mode: str, directory: Union[str, Path] = "."
) -> tuple[list[int], str]:
    """Find the cross-section indices and half-level code of a variable.

    Args:
        variable: Variable name.
        mode: Cross-section mode: ``"xy"``, ``"xz"`` or ``"yz"``.
        directory: Directory with the cross-section files.

    Returns:
        The sorted cross-section indices and the three-character half-level
        code (e.g. ``"001"``) from the file names.

    Raises:
        ValueError: If ``mode`` is invalid.
        FileNotFoundError: If no cross-section file is found.
    """
    if mode not in CROSS_MODES:
        raise ValueError('"mode" should be in {"xy", "xz", "yz"}')

    directory = Path(directory)
    files = list(directory.glob(f"{variable}.{mode}.*.*"))
    if len(files) == 0:
        raise FileNotFoundError(f"Cannot find any {mode} cross-section of {variable}")

    # File names are <variable>.<mode>.<halflevel>.<index>.<time>
    parts = files[0].name.split(".")
    time = parts[-1]
    halflevel = parts[-3]
    files = directory.glob(f"{variable}.{mode}.*.*.{time}")

    indices = sorted(int(f.name.split(".")[-2]) for f in files)
    return indices, halflevel


def _run_workers(
    worker: Callable[[tuple[list[str], _ConfigT]], list[Path]],
    variables: list[str],
    config: _ConfigT,
    nprocs: int,
) -> list[Path]:
    """Convert variables in parallel, one task per variable.

    A worker process takes the next variable when it has finished one. With one
    process the worker runs in the current process.

    Args:
        worker: Module-level function called with ``(variables, config)`` that
            returns the output files it failed to write.
        variables: Variables to process.
        config: Picklable settings passed unchanged to every worker.
        nprocs: Maximum number of worker processes.

    Returns:
        Output files that failed, from all workers.
    """
    nprocs = max(1, min(nprocs, len(variables)))
    if nprocs == 1:
        return worker((variables, config))

    # macOS defaults to "spawn", which re-imports the caller's main module.
    context = multiprocessing.get_context(
        "fork" if platform.system() == "Darwin" else None
    )
    with context.Pool(processes=nprocs) as pool:
        tasks = [([variable], config) for variable in variables]
        results = pool.map(worker, tasks, chunksize=1)
    return [path for failed in results for path in failed]


# Cross-sections


@dataclass(frozen=True)
class _CrossConfig:
    """Settings shared by all cross-section conversion workers."""

    directory: Path
    modes: list[str]
    start_time: float
    end_time: float
    sample_time: float
    iotimeprec: float
    indexes: Optional[list[int]]
    itot: int
    jtot: int
    ktot: int
    grid: Grid
    precision: Optional[Precision]
    compression: bool
    overwrite: bool
    output_directory: Path
    append: bool


def _prepare_output_file(filename: Path, overwrite: bool, append: bool) -> bool:
    """Return whether to write an output file, given that it may exist.

    Args:
        filename: NetCDF file to write.
        overwrite: Replace an existing file.
        append: Append to an existing file.

    Returns:
        False if an existing file is kept and must not be written.
    """
    if not filename.is_file():
        if append:
            logger.info("%s does not exist yet. Creating it.", filename)
        return True
    if overwrite:
        logger.info("Overwriting %s", filename)
        return True
    if append:
        logger.info("Appending to %s", filename)
        return True
    logger.info("%s already exists. Skipping...", filename)
    return False


@contextmanager
def _open_output_file(
    filename: Path,
    grid: Grid,
    varname: str,
    dimensions: dict[str, Union[range, list[int]]],
    precision: Optional[Precision],
    compression: bool,
    append: bool,
    least_significant_digit: Optional[int] = None,
    chunksizes: Optional[tuple[int, ...]] = None,
) -> Iterator[_NcFileWriter]:
    """Open an output file that only appears under its name once it is complete.

    A new file is written under a temporary name and renamed at the end. If the
    conversion fails, it is removed, so that a later run does not skip a partial
    file, and an existing file that was to be overwritten is kept. An existing
    file is appended to in place.

    Args:
        filename: NetCDF file to write.
        grid: Grid of the run, used to fill the coordinates.
        varname: Name of the variable.
        dimensions: Indices to keep of every dimension.
        precision: Precision of the data, or None for the one of the run.
        compression: Enable zlib compression.
        append: Append to ``filename`` if it exists.
        least_significant_digit: Number of decimals to keep.
        chunksizes: Chunk sizes of a new file, or None for the default.

    Yields:
        Writer of the file.
    """
    appending = append and filename.is_file()
    # The leading dot hides the file from the searches for binary output.
    path = filename if appending else filename.with_name(f".{filename.name}.part")
    try:
        ncfile = _NcFileWriter(
            grid,
            path,
            varname,
            dimensions,
            precision,
            compression,
            least_significant_digit,
            append=appending,
            chunksizes=chunksizes,
        )
        try:
            yield ncfile
        finally:
            ncfile.close()
        if not appending:
            path.replace(filename)
    finally:
        if not appending:
            path.unlink(missing_ok=True)


def _output_times(start_time: float, end_time: float, sample_time: float) -> np.ndarray:
    """Return the output times [s] from ``start_time`` up to ``end_time``."""
    # The small offset keeps an end time that is a multiple of the interval.
    n_intervals = math.floor((end_time - start_time) / sample_time + 1e-6)
    return start_time + sample_time * np.arange(n_intervals + 1)


def _convert_cross_section(variable: str, mode: str, cfg: _CrossConfig) -> None:
    """Convert all times and indices of one variable and mode to NetCDF."""
    directory = cfg.directory

    # Surface fields are written as <variable>.xy.<halflevel>.<time> and only
    # exist in xy mode. A restarted run in a new directory need not have a
    # file at its start time, so any time is accepted.
    at_surface = any(
        len(path.name.split(".")) == 4
        for path in directory.glob(f"{variable}.xy.000.*")
    )
    if at_surface and mode != "xy":
        return

    filename = cfg.output_directory / f"{variable}.{mode}.nc"
    if not _prepare_output_file(filename, cfg.overwrite, cfg.append):
        return

    halflevel = "000"
    indexes: list[int] = [-1]
    if not at_surface:
        if cfg.indexes is None:
            indexes, halflevel = get_cross_indices(variable, mode, directory)
        else:
            indexes = cfg.indexes
            pattern = f"{variable}.{mode}.*.{indexes[0]:05d}.*"
            files = list(directory.glob(pattern))
            if len(files) == 0:
                raise FileNotFoundError(f"Cannot find any cross-section {pattern}")
            halflevel = files[0].name.split(".")[-3]

    # The sliced dimension is left empty and filled with the selected indices.
    sliced = None if at_surface else CROSS_SLICED_DIM[mode]
    sizes = {"z": cfg.ktot, "y": cfg.jtot, "x": cfg.itot}
    dim: dict[str, Union[range, list[int]]] = {"time": []}
    n = 1
    for name in cross_dim_names(halflevel, at_surface):
        if name[0] == sliced:
            dim[name] = []
        else:
            dim[name] = range(sizes[name[0]])
            n *= sizes[name[0]]

    with _open_output_file(
        filename,
        cfg.grid,
        variable,
        dim,
        cfg.precision,
        cfg.compression,
        append=cfg.append,
    ) as ncfile:
        for key, val in dim.items():
            if key != "time" and val == []:
                ncfile.set_coordinate(key, cfg.grid.dim[key][indexes])

        tolerance = 0.5 * 10**cfg.iotimeprec
        t = ncfile.n_existing
        for time in _output_times(cfg.start_time, cfg.end_time, cfg.sample_time):
            if not ncfile.is_new(time, tolerance):
                continue

            otime = round(time / 10**cfg.iotimeprec)
            if at_surface:
                files = [directory / f"{variable}.{mode}.{halflevel}.{otime:07d}"]
            else:
                files = [
                    directory / f"{variable}.{mode}.{halflevel}.{index:05d}.{otime:07d}"
                    for index in indexes
                ]
            missing = [file.name for file in files if not file.is_file()]
            if missing:
                logger.warning(
                    "Skipping time=%7i of %s. Missing: %s",
                    otime,
                    variable,
                    ", ".join(missing),
                )
                continue

            for k, file in enumerate(files):
                logger.info(
                    "Processing %8s, time=%7i, index=%4i", variable, otime, indexes[k]
                )
                data = BinaryReader(cfg.grid, file).read(n)
                if at_surface:
                    ncfile.var[t, :, :] = data
                elif mode == "xy":
                    ncfile.var[t, k, :, :] = data
                elif mode == "xz":
                    ncfile.var[t, :, k, :] = data
                else:
                    ncfile.var[t, :, :, k] = data
            # The time comes last, so a failed read leaves it masked and a later
            # append writes this time again.
            ncfile.dimvar["time"][t] = time
            t += 1

        if t == ncfile.n_existing:
            if not ncfile.appending:
                raise FileNotFoundError(
                    f"No {mode} cross-sections of {variable} between "
                    f"{cfg.start_time:g} s and {cfg.end_time:g} s"
                )
            logger.info("No new times of %s to append to %s.", variable, filename)


def _cross_section_worker(args: tuple[list[str], _CrossConfig]) -> list[Path]:
    """Convert a chunk of variables; failures are logged and returned.

    A mode without any cross-section of a variable is skipped if the variable
    has cross-sections in another mode, because ``xy`` is added to the modes
    for vertically integrated variables only. Without cross-sections in any
    mode, all its files count as failed.
    """
    variables, cfg = args

    failed = []
    for variable in variables:
        missing = []
        for mode in cfg.modes:
            target = cfg.output_directory / f"{variable}.{mode}.nc"
            try:
                _convert_cross_section(variable, mode, cfg)
            except FileNotFoundError as ex:
                missing.append((target, ex))
            except Exception:
                logger.exception("Failed to create %s", target)
                failed.append(target)

        if len(missing) < len(cfg.modes):
            for target, ex in missing:
                logger.info("Skipping %s: %s", target, ex)
        else:
            for target, ex in missing:
                logger.warning("Failed to create %s: %s", target, ex)
                failed.append(target)
    return failed


def convert_cross_sections(
    directory: Union[str, Path],
    ini_file: Union[str, Path],
    variables: Optional[Union[str, list[str]]] = None,
    modes: Optional[list[str]] = None,
    indexes: Optional[list[int]] = None,
    precision: Optional[Union[Precision, str]] = Precision.SINGLE,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    sample_time: Optional[float] = None,
    order: Optional[int] = None,
    compression: bool = True,
    nprocs: int = 1,
    overwrite: bool = False,
    output_directory: Optional[Union[str, Path]] = None,
    append: bool = False,
) -> list[Path]:
    """Convert binary cross-sections to one NetCDF file per variable and mode.

    Output files are named ``<variable>.<mode>.nc`` and written to
    ``output_directory``. A time without all its files is left out with a
    warning. A variable that fails to convert is logged and skipped, and leaves
    no new or changed file unless it is appended to.

    Args:
        directory: Case directory with the namelist, grid and cross-section
            files.
        ini_file: Namelist ``.ini`` file, relative to ``directory``.
        variables: Variables to convert. Defaults to ``[cross] crosslist``,
            or none if ``[cross] swcross`` is off.
        modes: Cross-section modes (``"xy"``, ``"xz"``, ``"yz"``). Defaults
            to the modes in the ``[cross]`` group. ``xy`` is added for
            vertically integrated or averaged variables.
        indexes: Cross-section indices. Defaults to all found on disk.
        precision: Precision of the NetCDF files, or None for the precision
            of the run.
        start_time: First time to convert [s]. Defaults to
            ``[time] starttime``.
        end_time: Last time to convert [s]. Defaults to ``[time] endtime``.
        sample_time: Interval between converted times [s]. Defaults to
            ``[cross] sampletime``.
        order: Spatial order (2 or 4). Defaults to ``[grid] swspatialorder``.
        compression: Enable zlib compression.
        nprocs: Maximum number of worker processes. At most one per variable
            is used.
        overwrite: Overwrite existing NetCDF files.
        output_directory: Directory of the NetCDF files. Defaults to
            ``directory``.
        append: Add the times later than the last time of an existing NetCDF
            file to that file, e.g. after a restart. Times up to the last one
            are kept, also if the restart began earlier. The variable, the
            coordinates and the cross-section indices must match. A missing
            file is created.

    Returns:
        NetCDF files that could not be written.

    Raises:
        ValueError: If both ``append`` and ``overwrite`` are set.
    """
    if append and overwrite:
        raise ValueError("'append' and 'overwrite' cannot both be set.")

    directory = Path(directory)
    nl = Namelist(directory / ini_file)

    # MicroHH writes no cross-sections unless [cross] swcross is set.
    if variables is None and not _switch_on(nl.get("cross", "swcross", 0)):
        logger.info("[cross] swcross is off in %s. No cross-sections.", ini_file)
        return []

    itot = nl["grid"]["itot"]
    jtot = nl["grid"]["jtot"]
    ktot = nl["grid"]["ktot"]

    t_start = float(nl["time"]["starttime"] if start_time is None else start_time)
    t_end = float(nl["time"]["endtime"] if end_time is None else end_time)
    t_sample = float(nl["cross"]["sampletime"] if sample_time is None else sample_time)

    if modes is None:
        modes = [mode for mode in CROSS_MODES if mode in nl["cross"]]
        if "xy" not in modes:
            for v in np.atleast_1d(nl["cross"]["crosslist"]):
                # Vertically integrated/averaged variables only exist as xy
                # cross-section.
                if "path" in v or v.endswith(("_ueff", "_veff")):
                    modes.append("xy")
                    break

    if variables is None:
        variables = nl["cross"]["crosslist"]
    variables_list = [str(v) for v in np.atleast_1d(variables or [])]
    if len(variables_list) == 0:
        return []

    spatial_order = int(nl["grid"].get("swspatialorder", 2) if order is None else order)

    cfg = _CrossConfig(
        directory=directory,
        modes=modes,
        start_time=t_start,
        end_time=t_end,
        sample_time=t_sample,
        iotimeprec=nl["time"].get("iotimeprec", 0.0),
        indexes=indexes,
        itot=itot,
        jtot=jtot,
        ktot=ktot,
        grid=Grid(
            itot, jtot, ktot, order=spatial_order, filename=directory / "grid.0000000"
        ),
        precision=None if precision is None else Precision(precision),
        compression=compression,
        overwrite=overwrite,
        output_directory=directory
        if output_directory is None
        else Path(output_directory),
        append=append,
    )
    return _run_workers(_cross_section_worker, variables_list, cfg, nprocs)


# 3D fields


@dataclass(frozen=True)
class _FieldConfig:
    """Settings shared by all 3D conversion workers."""

    directory: Path
    itot: int
    jtot: int
    kmax: int
    start_time: float
    end_time: float
    sample_time: float
    iotimeprec: float
    doubledump: bool
    grid: Grid
    precision: Optional[Precision]
    compression: bool
    overwrite: bool
    output_directory: Path
    append: bool
    least_significant_digit: Optional[int] = None


def _available_dump_times(directory: Path) -> set[int]:
    """Return the integer output times of all ``*.<7 digits>`` files."""
    available_times = set()
    for entry in directory.iterdir():
        name = entry.name
        if name.startswith(".") or "." not in name or not entry.is_file():
            continue
        suffix = name.rsplit(".", 1)[-1]
        if len(suffix) == 7 and suffix.isdigit():
            available_times.add(int(suffix))
    return available_times


def _write_field(
    ncfile: _NcFileWriter, variable: str, otime: int, tout: int, cfg: _FieldConfig
) -> bool:
    """Write one dump of ``variable`` at output time ``otime`` to index ``tout``.

    Returns:
        False if the dump file does not exist.
    """
    try:
        fin = BinaryReader(cfg.grid, cfg.directory / f"{variable}.{otime:07d}")
    except FileNotFoundError as ex:
        logger.warning("%s", ex)
        return False

    logger.info("Processing %8s, time=%7i", variable, otime)
    # A file from an earlier version that is appended to has other chunks.
    chunks = ncfile.var.chunking()
    depth = FIELD_CHUNK_LEVELS if chunks == "contiguous" else chunks[1]
    for start in range(0, cfg.kmax, depth):
        stop = min(start + depth, cfg.kmax)
        slab = fin.read((stop - start) * cfg.jtot * cfg.itot)
        ncfile.var[tout, start:stop, :, :] = slab.reshape(-1, cfg.jtot, cfg.itot)
    # The time comes last, so a failed read leaves it masked and a later
    # append writes this time again.
    ncfile.dimvar["time"][tout] = otime * 10**cfg.iotimeprec
    return True


def _convert_field(variable: str, cfg: _FieldConfig) -> None:
    """Convert all dump times of one variable to ``<variable>.nc``."""
    filename = cfg.output_directory / f"{variable}.nc"
    if not _prepare_output_file(filename, cfg.overwrite, cfg.append):
        return

    z, y, x = field_dim_names(variable)
    dim: dict[str, Union[range, list[int]]] = {
        "time": [],
        z: range(cfg.kmax),
        y: range(cfg.jtot),
        x: range(cfg.itot),
    }

    with _open_output_file(
        filename,
        cfg.grid,
        variable,
        dim,
        cfg.precision,
        cfg.compression,
        append=cfg.append,
        least_significant_digit=cfg.least_significant_digit,
        chunksizes=(
            1,
            min(FIELD_CHUNK_LEVELS, cfg.kmax),
            min(FIELD_CHUNK_CELLS, cfg.jtot),
            min(FIELD_CHUNK_CELLS, cfg.itot),
        ),
    ) as ncfile:
        # Times already in an existing file, such as the restart time written
        # by the first run, are not added again.
        tolerance = 0.5 * 10**cfg.iotimeprec
        tout = ncfile.n_existing
        for time in _output_times(cfg.start_time, cfg.end_time, cfg.sample_time):
            otime = round(time / 10**cfg.iotimeprec)
            otimes = [otime]
            time_file = cfg.directory / f"time.{otime:07d}"
            if cfg.doubledump and time_file.is_file():
                # The extra dump lies one model time step before the regular
                # one; time.<otime> holds the iteration time and step [ns].
                timedata = struct.unpack("=QQi", time_file.read_bytes())
                extra_time = timedata[0] - timedata[1]
                if extra_time >= 0:
                    otimes.insert(
                        0, math.floor(extra_time * 10 ** (-cfg.iotimeprec - 9))
                    )

            for dump_time in otimes:
                if ncfile.is_new(dump_time * 10**cfg.iotimeprec, tolerance):
                    tout += _write_field(ncfile, variable, dump_time, tout, cfg)

        if tout == ncfile.n_existing:
            if not ncfile.appending:
                raise FileNotFoundError(f"No dump files of {variable} found")
            logger.info("No new times of %s to append to %s.", variable, filename)


def _field_worker(args: tuple[list[str], _FieldConfig]) -> list[Path]:
    """Convert a chunk of variables; failures are logged and returned."""
    variables, cfg = args
    failed = []
    for variable in variables:
        target = cfg.output_directory / f"{variable}.nc"
        try:
            _convert_field(variable, cfg)
        except FileNotFoundError as ex:
            logger.warning("Failed to create %s: %s", target, ex)
            failed.append(target)
        except Exception:
            logger.exception("Failed to create %s", target)
            failed.append(target)
    return failed


def convert_3d_fields(
    directory: Union[str, Path],
    ini_file: Union[str, Path],
    variables: Optional[Union[str, list[str]]] = None,
    precision: Optional[Union[Precision, str]] = Precision.SINGLE,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    sample_time: Optional[float] = None,
    order: Optional[int] = None,
    kmax: Optional[int] = None,
    compression: bool = True,
    nprocs: int = 1,
    overwrite: bool = False,
    output_directory: Optional[Union[str, Path]] = None,
    append: bool = False,
    least_significant_digit: Optional[int] = None,
) -> list[Path]:
    """Convert binary 3D field dumps to one NetCDF file per variable.

    Output files are named ``<variable>.nc`` and written to
    ``output_directory``. The end time is cut back to the last time for which
    dump files exist. An earlier time without a dump file is left out with a
    warning. A variable that fails to convert is logged and skipped, and leaves
    no new or changed file unless it is appended to.

    Args:
        directory: Case directory with the namelist, grid and dump files.
        ini_file: Namelist ``.ini`` file, relative to ``directory``.
        variables: Variables to convert. Defaults to ``[dump] dumplist``,
            or none if ``[dump] swdump`` is off.
        precision: Precision of the NetCDF files, or None for the precision
            of the run.
        start_time: First time to convert [s]. Defaults to
            ``[time] starttime``.
        end_time: Last time to convert [s]. Defaults to ``[time] endtime``.
        sample_time: Interval between converted times [s]. Defaults to
            ``[dump] sampletime``.
        order: Spatial order (2 or 4). Defaults to ``[grid] swspatialorder``.
        kmax: Only convert the lowest ``kmax`` levels.
        compression: Enable zlib compression.
        nprocs: Maximum number of worker processes. At most one per variable
            is used.
        overwrite: Overwrite existing NetCDF files.
        output_directory: Directory of the NetCDF files. Defaults to
            ``directory``.
        append: Add the times later than the last time of an existing NetCDF
            file to that file, e.g. after a restart. Times up to the last one
            are kept, also if the restart began earlier. The variable and the
            coordinates must match. A missing file is created.
        least_significant_digit: Number of decimals to keep, e.g. 3 for
            0.001. The values are rounded before they are compressed, which
            makes the files about 2 to 3 times smaller for turbulent fields.
            The largest error is ``0.5 / 2**ceil(log2(10**digits))``, i.e.
            4.9e-4 for 3. None keeps all digits. Needs ``compression`` to
            save storage.

    Returns:
        NetCDF files that could not be written.

    Raises:
        ValueError: If both ``append`` and ``overwrite`` are set.
    """
    if append and overwrite:
        raise ValueError("'append' and 'overwrite' cannot both be set.")

    directory = Path(directory)
    nl = Namelist(directory / ini_file)

    # MicroHH writes no 3D fields unless [dump] swdump is set.
    if variables is None and not _switch_on(nl.get("dump", "swdump", 0)):
        logger.info("[dump] swdump is off in %s. No 3D fields.", ini_file)
        return []

    itot = nl["grid"]["itot"]
    jtot = nl["grid"]["jtot"]
    ktot = nl["grid"]["ktot"]
    n_levels = ktot if kmax is None else min(kmax, ktot)

    t_start = float(nl["time"]["starttime"] if start_time is None else start_time)
    t_end = float(nl["time"]["endtime"] if end_time is None else end_time)
    t_sample = float(nl["dump"]["sampletime"] if sample_time is None else sample_time)

    doubledump = _switch_on(nl.get("dump", default={}).get("swdoubledump", 0))
    iotimeprec = nl.get("time", default={}).get("iotimeprec", 0.0)

    if variables is None:
        variables = nl["dump"]["dumplist"]
    variables_list = [str(v) for v in np.atleast_1d(variables or [])]
    if len(variables_list) == 0:
        return []

    spatial_order = int(nl["grid"].get("swspatialorder", 2) if order is None else order)

    available_times = _available_dump_times(directory)
    dump_times = [
        time
        for time in _output_times(t_start, t_end, t_sample)
        if round(time / 10**iotimeprec) in available_times
    ]
    if dump_times:
        t_end = float(dump_times[-1])

    grid = Grid(
        itot, jtot, ktot, order=spatial_order, filename=directory / "grid.0000000"
    )
    if n_levels < ktot:
        grid.dim["z"] = grid.dim["z"][:n_levels]
        grid.dim["zh"] = grid.dim["zh"][: n_levels + 1]

    cfg = _FieldConfig(
        directory=directory,
        itot=itot,
        jtot=jtot,
        kmax=n_levels,
        start_time=t_start,
        end_time=t_end,
        sample_time=t_sample,
        iotimeprec=iotimeprec,
        doubledump=doubledump,
        grid=grid,
        precision=None if precision is None else Precision(precision),
        compression=compression,
        overwrite=overwrite,
        output_directory=directory
        if output_directory is None
        else Path(output_directory),
        append=append,
        least_significant_digit=least_significant_digit,
    )
    return _run_workers(_field_worker, variables_list, cfg, nprocs)
