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
"""Convert MicroHH binary 3D field dumps to NetCDF.

Adapted from ``python/3d_to_nc.py`` of MicroHH
(https://github.com/microhh/microhh), as extended in the fork
https://github.com/Sandro-Meier-Empa/microhh (branch ``microhh-ch4``,
commit f6e14c68).
"""

import logging
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from microhh_processing_chain import microhh_tools as mht

logger = logging.getLogger(__name__)

# Variables located on the vertical half levels.
HALF_LEVEL_VARIABLES = ("w", "lflx", "sflx")


@dataclass(frozen=True)
class _DumpConfig:
    """Settings shared by all 3D conversion workers."""

    directory: Path
    itot: int
    jtot: int
    kmax: int
    starttime: float
    endtime: float
    sampletime: float
    iotimeprec: float
    doubledump: bool
    grid: mht.Grid
    precision: Optional[str]
    perslice: bool
    compression: bool
    overwrite: bool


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


def _write_dump(
    ncfile: mht.NcFileWriter, variable: str, otime: int, tout: int, cfg: _DumpConfig
) -> None:
    """Write one dump of ``variable`` at output time ``otime`` to index ``tout``."""
    try:
        fin = mht.BinaryReader(cfg.grid, cfg.directory / f"{variable}.{otime:07d}")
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


def _convert_dump(variable: str, cfg: _DumpConfig) -> None:
    """Convert all dump times of one variable to ``<variable>.nc``."""
    filename = cfg.directory / f"{variable}.nc"
    if filename.is_file():
        if cfg.overwrite:
            filename.unlink()
            logger.info("Overwriting %s", filename)
        else:
            logger.info("%s already exists. Skipping...", filename)
            return

    dim: dict[str, Union[range, list[int]]] = {
        "time": [],
        "z": range(cfg.kmax),
        "y": range(cfg.jtot),
        "x": range(cfg.itot),
    }
    if variable == "u":
        dim["xh"] = dim.pop("x")
    if variable == "v":
        dim["yh"] = dim.pop("y")
    if variable in HALF_LEVEL_VARIABLES:
        dim["zh"] = dim.pop("z")

    ncfile = mht.NcFileWriter(
        cfg.grid, filename, variable, dim, cfg.precision, cfg.compression
    )
    try:
        tout = 0
        times = np.arange(cfg.starttime, cfg.endtime + cfg.sampletime, cfg.sampletime)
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
                _write_dump(ncfile, variable, otime2, tout, cfg)
                tout += 1

            _write_dump(ncfile, variable, otime, tout, cfg)
            tout += 1
    finally:
        ncfile.close()


def _convert_to_nc_worker(args: tuple[list[str], _DumpConfig]) -> None:
    """Convert a chunk of variables; failures are logged, not raised."""
    variables, cfg = args
    for variable in variables:
        target = cfg.directory / f"{variable}.nc"
        try:
            _convert_dump(variable, cfg)
        except FileNotFoundError as ex:
            logger.warning("Failed to create %s: %s", target, ex)
        except Exception:
            logger.exception("Failed to create %s", target)


def run_conversion(
    filename: Union[str, Path],
    directory: Optional[Union[str, Path]] = None,
    variables: Optional[Union[str, list[str]]] = None,
    precision: Optional[str] = "single",
    order: Optional[int] = None,
    starttime: Optional[float] = None,
    endtime: Optional[float] = None,
    sampletime: Optional[float] = None,
    perslice: bool = False,
    compression: bool = True,
    kmax: Optional[int] = None,
    nprocs: Optional[int] = None,
    overwrite: bool = False,
) -> None:
    """Convert MicroHH binary 3D dumps to one NetCDF file per variable.

    Output files are named ``<variable>.nc`` and written to ``directory``. The
    end time is cut back to the last time for which dump files exist. A
    variable that fails to convert is logged and skipped.

    Args:
        filename: Namelist ``.ini`` file, relative to ``directory``.
        directory: Directory with the namelist, grid and dump files. Defaults
            to the current directory.
        variables: Variables to convert. Defaults to ``[dump] dumplist``.
        precision: ``"single"``, ``"double"``, or None for the run precision.
        order: Spatial order (2 or 4). Defaults to ``[grid] swspatialorder``.
        starttime: First time to convert [s]. Defaults to ``[time] starttime``.
        endtime: Last time to convert [s]. Defaults to ``[time] endtime``.
        sampletime: Interval between converted times [s]. Defaults to
            ``[dump] sampletime``.
        perslice: Read and write one horizontal slice at a time to save memory.
        compression: Enable zlib compression.
        kmax: Only convert the lowest ``kmax`` levels.
        nprocs: Maximum number of worker processes. Defaults to 1.
        overwrite: Overwrite existing NetCDF files.
    """
    directory = Path.cwd() if directory is None else Path(directory)
    nl = mht.Namelist(directory / filename)

    itot = nl["grid"]["itot"]
    jtot = nl["grid"]["jtot"]
    ktot = nl["grid"]["ktot"]
    n_levels = ktot if kmax is None else min(kmax, ktot)

    t_start = float(nl["time"]["starttime"] if starttime is None else starttime)
    t_end = float(nl["time"]["endtime"] if endtime is None else endtime)
    t_sample = float(nl["dump"]["sampletime"] if sampletime is None else sampletime)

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

    grid = mht.Grid(
        itot, jtot, ktot, order=spatial_order, filename=directory / "grid.0000000"
    )
    if n_levels < ktot:
        grid.dim["z"] = grid.dim["z"][:n_levels]
        grid.dim["zh"] = grid.dim["zh"][: n_levels + 1]

    cfg = _DumpConfig(
        directory=directory,
        itot=itot,
        jtot=jtot,
        kmax=n_levels,
        starttime=t_start,
        endtime=t_end,
        sampletime=t_sample,
        iotimeprec=iotimeprec,
        doubledump=doubledump,
        grid=grid,
        precision=precision,
        perslice=perslice,
        compression=compression,
        overwrite=overwrite,
    )
    mht.run_workers(_convert_to_nc_worker, variables_list, cfg, nprocs or 1)
