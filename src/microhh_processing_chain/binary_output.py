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
file per variable, or per variable and cross-section mode.

Adapted from ``python/microhh_tools.py``, ``python/cross_to_nc.py`` and
``python/3d_to_nc.py`` of MicroHH (https://github.com/microhh/microhh).
"""

import logging
import multiprocessing
import platform
import struct
import sys
from collections.abc import Callable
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
    has to be filled by the caller. The ``time`` coordinate is never filled.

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
    ) -> None:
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
            least_significant_digit=least_significant_digit,
        )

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
    worker: Callable[[tuple[list[str], _ConfigT]], None],
    variables: list[str],
    config: _ConfigT,
    nprocs: int,
) -> None:
    """Distribute variables round-robin over worker processes.

    With one process the worker runs in the current process.

    Args:
        worker: Module-level function called with ``(variables, config)``.
        variables: Variables to process.
        config: Picklable settings passed unchanged to every worker.
        nprocs: Maximum number of worker processes.
    """
    nprocs = max(1, min(nprocs, len(variables)))
    chunks = [(variables[i::nprocs], config) for i in range(nprocs)]
    if nprocs == 1:
        worker(chunks[0])
        return

    # macOS defaults to "spawn", which re-imports the caller's main module.
    context = multiprocessing.get_context(
        "fork" if platform.system() == "Darwin" else None
    )
    with context.Pool(processes=nprocs) as pool:
        pool.map(worker, chunks)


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


def _convert_cross_section(variable: str, mode: str, cfg: _CrossConfig) -> None:
    """Convert all times and indices of one variable and mode to NetCDF."""
    directory = cfg.directory
    otime = round(cfg.start_time / 10**cfg.iotimeprec)

    # Surface fields are written as <variable>.xy.<halflevel>.<time> and only
    # exist in xy mode.
    at_surface = (directory / f"{variable}.xy.000.{otime:07d}").is_file()
    if at_surface and mode != "xy":
        return

    filename = directory / f"{variable}.{mode}.nc"
    if filename.is_file():
        if cfg.overwrite:
            filename.unlink()
            logger.info("Overwriting %s", filename)
        else:
            logger.info("%s already exists. Skipping...", filename)
            return

    halflevel = "000"
    indexes: list[int] = [-1]
    if not at_surface:
        if cfg.indexes is None:
            indexes, halflevel = get_cross_indices(variable, mode, directory)
        else:
            indexes = cfg.indexes
            pattern = f"{variable}.{mode}.*.{indexes[0]:05d}.{otime:07d}"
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

    ncfile = _NcFileWriter(
        cfg.grid, filename, variable, dim, cfg.precision, cfg.compression
    )
    try:
        for key, val in dim.items():
            if key != "time" and val == []:
                ncfile.dimvar[key][:] = cfg.grid.dim[key][indexes]

        times = np.arange(
            cfg.start_time, cfg.end_time + cfg.sample_time, cfg.sample_time
        )
        for t, time in enumerate(times):
            otime = round(time / 10**cfg.iotimeprec)
            for k, index in enumerate(indexes):
                if at_surface:
                    f_in = f"{variable}.{mode}.{halflevel}.{otime:07d}"
                else:
                    f_in = f"{variable}.{mode}.{halflevel}.{index:05d}.{otime:07d}"
                try:
                    fin = BinaryReader(cfg.grid, directory / f_in)
                except FileNotFoundError as ex:
                    logger.warning("%s", ex)
                    break

                logger.info(
                    "Processing %8s, time=%7i, index=%4i", variable, otime, index
                )
                ncfile.dimvar["time"][t] = time

                if at_surface:
                    ncfile.var[t, :, :] = fin.read(n)
                elif mode == "xy":
                    ncfile.var[t, k, :, :] = fin.read(n)
                elif mode == "xz":
                    ncfile.var[t, :, k, :] = fin.read(n)
                else:
                    ncfile.var[t, :, :, k] = fin.read(n)
    finally:
        ncfile.close()


def _cross_section_worker(args: tuple[list[str], _CrossConfig]) -> None:
    """Convert a chunk of variables; failures are logged, not raised."""
    variables, cfg = args

    for variable in variables:
        for mode in cfg.modes:
            target = cfg.directory / f"{variable}.{mode}.nc"
            try:
                _convert_cross_section(variable, mode, cfg)
            except FileNotFoundError as ex:
                logger.warning("Failed to create %s: %s", target, ex)
            except Exception:
                logger.exception("Failed to create %s", target)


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
) -> None:
    """Convert binary cross-sections to one NetCDF file per variable and mode.

    Output files are named ``<variable>.<mode>.nc`` and written to
    ``directory``. A variable that fails to convert is logged and skipped.

    Args:
        directory: Case directory with the namelist, grid and cross-section
            files.
        ini_file: Namelist ``.ini`` file, relative to ``directory``.
        variables: Variables to convert. Defaults to ``[cross] crosslist``.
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
        nprocs: Maximum number of worker processes.
        overwrite: Overwrite existing NetCDF files.
    """
    directory = Path(directory)
    nl = Namelist(directory / ini_file)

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
        return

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
    )
    _run_workers(_cross_section_worker, variables_list, cfg, nprocs)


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
    perslice: bool
    compression: bool
    overwrite: bool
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
) -> None:
    """Write one dump of ``variable`` at output time ``otime`` to index ``tout``."""
    try:
        fin = BinaryReader(cfg.grid, cfg.directory / f"{variable}.{otime:07d}")
    except FileNotFoundError as ex:
        logger.warning("%s", ex)
        return

    logger.info("Processing %8s, time=%7i", variable, otime)
    ncfile.dimvar["time"][tout] = otime * 10**cfg.iotimeprec
    n_horizontal = cfg.itot * cfg.jtot
    if cfg.perslice:
        for k in range(cfg.kmax):
            ncfile.var[tout, k, :, :] = fin.read(n_horizontal)
    else:
        ncfile.var[tout, :, :, :] = fin.read(n_horizontal * cfg.kmax)


def _convert_field(variable: str, cfg: _FieldConfig) -> None:
    """Convert all dump times of one variable to ``<variable>.nc``."""
    filename = cfg.directory / f"{variable}.nc"
    if filename.is_file():
        if cfg.overwrite:
            filename.unlink()
            logger.info("Overwriting %s", filename)
        else:
            logger.info("%s already exists. Skipping...", filename)
            return

    z, y, x = field_dim_names(variable)
    dim: dict[str, Union[range, list[int]]] = {
        "time": [],
        z: range(cfg.kmax),
        y: range(cfg.jtot),
        x: range(cfg.itot),
    }

    ncfile = _NcFileWriter(
        cfg.grid,
        filename,
        variable,
        dim,
        cfg.precision,
        cfg.compression,
        cfg.least_significant_digit,
    )
    try:
        tout = 0
        times = np.arange(
            cfg.start_time, cfg.end_time + cfg.sample_time, cfg.sample_time
        )
        for t, time in enumerate(times):
            otime = round(time / 10**cfg.iotimeprec)
            if cfg.doubledump and t > 0:
                # The extra dump is written one time step before the regular
                # one; time.<otime> holds the iteration time and step [ns].
                time_file = cfg.directory / f"time.{otime:07d}"
                timedata = struct.unpack("=QQi", time_file.read_bytes())
                otime2 = round(
                    (timedata[0] - timedata[1]) * 10 ** (-cfg.iotimeprec - 9) - 0.5
                )
                _write_field(ncfile, variable, otime2, tout, cfg)
                tout += 1

            _write_field(ncfile, variable, otime, tout, cfg)
            tout += 1
    finally:
        ncfile.close()


def _field_worker(args: tuple[list[str], _FieldConfig]) -> None:
    """Convert a chunk of variables; failures are logged, not raised."""
    variables, cfg = args
    for variable in variables:
        target = cfg.directory / f"{variable}.nc"
        try:
            _convert_field(variable, cfg)
        except FileNotFoundError as ex:
            logger.warning("Failed to create %s: %s", target, ex)
        except Exception:
            logger.exception("Failed to create %s", target)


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
    perslice: bool = False,
    compression: bool = True,
    nprocs: int = 1,
    overwrite: bool = False,
    least_significant_digit: Optional[int] = None,
) -> None:
    """Convert binary 3D field dumps to one NetCDF file per variable.

    Output files are named ``<variable>.nc`` and written to ``directory``. The
    end time is cut back to the last time for which dump files exist. A
    variable that fails to convert is logged and skipped.

    Args:
        directory: Case directory with the namelist, grid and dump files.
        ini_file: Namelist ``.ini`` file, relative to ``directory``.
        variables: Variables to convert. Defaults to ``[dump] dumplist``.
        precision: Precision of the NetCDF files, or None for the precision
            of the run.
        start_time: First time to convert [s]. Defaults to
            ``[time] starttime``.
        end_time: Last time to convert [s]. Defaults to ``[time] endtime``.
        sample_time: Interval between converted times [s]. Defaults to
            ``[dump] sampletime``.
        order: Spatial order (2 or 4). Defaults to ``[grid] swspatialorder``.
        kmax: Only convert the lowest ``kmax`` levels.
        perslice: Read and write one horizontal slice at a time to save memory.
        compression: Enable zlib compression.
        nprocs: Maximum number of worker processes.
        overwrite: Overwrite existing NetCDF files.
        least_significant_digit: Number of decimals to keep, e.g. 3 for
            0.001. The values are rounded before they are compressed, which
            makes the files about 2 to 3 times smaller for turbulent fields.
            The largest error is ``0.5 / 2**ceil(log2(10**digits))``, i.e.
            4.9e-4 for 3. None keeps all digits. Needs ``compression`` to
            save storage.
    """
    directory = Path(directory)
    nl = Namelist(directory / ini_file)

    itot = nl["grid"]["itot"]
    jtot = nl["grid"]["jtot"]
    ktot = nl["grid"]["ktot"]
    n_levels = ktot if kmax is None else min(kmax, ktot)

    t_start = float(nl["time"]["starttime"] if start_time is None else start_time)
    t_end = float(nl["time"]["endtime"] if end_time is None else end_time)
    t_sample = float(nl["dump"]["sampletime"] if sample_time is None else sample_time)

    doubledump = nl.get("dump", default={}).get("swdoubledump", 0) == 1
    iotimeprec = nl.get("time", default={}).get("iotimeprec", 0.0)

    if variables is None:
        variables = nl["dump"]["dumplist"]
    variables_list = [str(v) for v in np.atleast_1d(variables or [])]
    if len(variables_list) == 0:
        return

    spatial_order = int(nl["grid"].get("swspatialorder", 2) if order is None else order)

    available_times = _available_dump_times(directory)
    for time in np.arange(t_start, t_end, t_sample):
        if round(time / 10**iotimeprec) not in available_times:
            t_end = float(time - t_sample)
            break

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
        perslice=perslice,
        compression=compression,
        overwrite=overwrite,
        least_significant_digit=least_significant_digit,
    )
    _run_workers(_field_worker, variables_list, cfg, nprocs)
