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
"""Convert MicroHH binary cross-sections to NetCDF.

Adapted from ``python/cross_to_nc.py`` of MicroHH
(https://github.com/microhh/microhh), as extended in the fork
https://github.com/Sandro-Meier-Empa/microhh (branch ``microhh-ch4``,
commit f6e14c68).
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from microhh_processing_chain import microhh_tools as mht

logger = logging.getLogger(__name__)

CROSS_MODES = ("xy", "xz", "yz")


@dataclass(frozen=True)
class _CrossConfig:
    """Settings shared by all cross-section conversion workers."""

    directory: Path
    modes: list[str]
    starttime: float
    endtime: float
    sampletime: float
    iotimeprec: float
    indexes: Optional[list[int]]
    itot: int
    jtot: int
    ktot: int
    grid: mht.Grid
    precision: Optional[str]
    compression: bool
    overwrite: bool


def _convert_cross(variable: str, mode: str, cfg: _CrossConfig) -> None:
    """Convert all times and indices of one variable and mode to NetCDF."""
    directory = cfg.directory
    otime = round(cfg.starttime / 10**cfg.iotimeprec)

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
            indexes, halflevel = mht.get_cross_indices(variable, mode, directory)
        else:
            indexes = cfg.indexes
            pattern = f"{variable}.{mode}.*.{indexes[0]:05d}.{otime:07d}"
            files = list(directory.glob(pattern))
            if len(files) == 0:
                raise FileNotFoundError(f"Cannot find any cross-section {pattern}")
            halflevel = files[0].name.split(".")[-3]

    dim: dict[str, Union[range, list[int]]] = {
        "time": [],
        "z": range(cfg.ktot),
        "y": range(cfg.jtot),
        "x": range(cfg.itot),
    }

    # The sliced dimension is left empty and filled with the selected indices.
    if at_surface:
        dim.pop("z")
        n = cfg.itot * cfg.jtot
    elif mode == "xy":
        dim["z"] = []
        n = cfg.itot * cfg.jtot
    elif mode == "xz":
        dim["y"] = []
        n = cfg.itot * cfg.ktot
    else:
        dim["x"] = []
        n = cfg.ktot * cfg.jtot

    if halflevel[0] == "1":
        dim["xh"] = dim.pop("x")
    if halflevel[1] == "1":
        dim["yh"] = dim.pop("y")
    if halflevel[2] == "1" and "z" in dim:
        dim["zh"] = dim.pop("z")

    ncfile = mht.NcFileWriter(
        cfg.grid, filename, variable, dim, cfg.precision, cfg.compression
    )
    try:
        for key, val in dim.items():
            if key != "time" and val == []:
                ncfile.dimvar[key][:] = cfg.grid.dim[key][indexes]

        times = np.arange(cfg.starttime, cfg.endtime + cfg.sampletime, cfg.sampletime)
        for t, time in enumerate(times):
            otime = round(time / 10**cfg.iotimeprec)
            for k, index in enumerate(indexes):
                if at_surface:
                    f_in = f"{variable}.{mode}.{halflevel}.{otime:07d}"
                else:
                    f_in = f"{variable}.{mode}.{halflevel}.{index:05d}.{otime:07d}"
                try:
                    fin = mht.BinaryReader(cfg.grid, directory / f_in)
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


def _convert_to_nc_worker(args: tuple[list[str], _CrossConfig]) -> None:
    """Convert a chunk of variables; failures are logged, not raised."""
    variables, cfg = args

    for variable in variables:
        for mode in cfg.modes:
            target = cfg.directory / f"{variable}.{mode}.nc"
            try:
                _convert_cross(variable, mode, cfg)
            except FileNotFoundError as ex:
                logger.warning("Failed to create %s: %s", target, ex)
            except Exception:
                logger.exception("Failed to create %s", target)


def run_conversion(
    filename: Union[str, Path],
    directory: Optional[Union[str, Path]] = None,
    modes: Optional[list[str]] = None,
    variables: Optional[Union[str, list[str]]] = None,
    indexes: Optional[list[int]] = None,
    starttime: Optional[float] = None,
    endtime: Optional[float] = None,
    sampletime: Optional[float] = None,
    precision: Optional[str] = "single",
    nprocs: int = 1,
    compression: bool = True,
    order: Optional[int] = None,
    overwrite: bool = False,
) -> None:
    """Convert MicroHH binary cross-sections to one NetCDF file per variable and mode.

    Output files are named ``<variable>.<mode>.nc`` and written to
    ``directory``. A variable that fails to convert is logged and skipped.

    Args:
        filename: Namelist ``.ini`` file, relative to ``directory``.
        directory: Directory with the namelist, grid and cross-section files.
            Defaults to the current directory.
        modes: Cross-section modes (``"xy"``, ``"xz"``, ``"yz"``). Defaults
            to the modes in the ``[cross]`` group. ``xy`` is added for
            vertically integrated or averaged variables.
        variables: Variables to convert. Defaults to ``[cross] crosslist``.
        indexes: Cross-section indices. Defaults to all found on disk.
        starttime: First time to convert [s]. Defaults to ``[time] starttime``.
        endtime: Last time to convert [s]. Defaults to ``[time] endtime``.
        sampletime: Interval between converted times [s]. Defaults to
            ``[cross] sampletime``.
        precision: ``"single"``, ``"double"``, or None for the run precision.
        nprocs: Maximum number of worker processes.
        compression: Enable zlib compression.
        order: Spatial order (2 or 4). Defaults to ``[grid] swspatialorder``.
        overwrite: Overwrite existing NetCDF files.
    """
    directory = Path.cwd() if directory is None else Path(directory)
    nl = mht.Namelist(directory / filename)

    itot = nl["grid"]["itot"]
    jtot = nl["grid"]["jtot"]
    ktot = nl["grid"]["ktot"]

    t_start = float(nl["time"]["starttime"] if starttime is None else starttime)
    t_end = float(nl["time"]["endtime"] if endtime is None else endtime)
    t_sample = float(nl["cross"]["sampletime"] if sampletime is None else sampletime)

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
        starttime=t_start,
        endtime=t_end,
        sampletime=t_sample,
        iotimeprec=nl["time"].get("iotimeprec", 0.0),
        indexes=indexes,
        itot=itot,
        jtot=jtot,
        ktot=ktot,
        grid=mht.Grid(
            itot, jtot, ktot, order=spatial_order, filename=directory / "grid.0000000"
        ),
        precision=precision,
        compression=compression,
        overwrite=overwrite,
    )
    mht.run_workers(_convert_to_nc_worker, variables_list, cfg, nprocs)
