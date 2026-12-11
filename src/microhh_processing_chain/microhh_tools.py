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
"""Read and write MicroHH namelists, grids and binary fields.

Adapted from ``python/microhh_tools.py`` of MicroHH
(https://github.com/microhh/microhh), as extended in the fork
https://github.com/Sandro-Meier-Empa/microhh (branch ``microhh-ch4``,
commit f6e14c68). Only the parts used by the processing chain are kept, so the
chain works with any MicroHH branch.
"""

import multiprocessing
import platform
import sys
from collections.abc import Callable, ItemsView, KeysView, ValuesView
from pathlib import Path
from typing import Any, Optional, TypeVar, Union

import netCDF4
import numpy as np

# Namelist values are duck-typed from the INI text: int, float, str or a list
# of those. Callers rely on that dynamic typing (arithmetic on grid sizes,
# string checks on switches), so the value type is deliberately open.
NamelistValue = Any

ConfigT = TypeVar("ConfigT")


def _int_or_float_or_str(value: str) -> Union[int, float, str]:
    """Convert a namelist string to int, float or str."""
    try:
        if "." in value or "e" in value.lower():
            return float(value)
        return int(float(value))
    except (ValueError, OverflowError):
        return value.rstrip()


def _convert_value(value: str) -> NamelistValue:
    """Convert a namelist value or comma-separated list."""
    if "," in value:
        return [_int_or_float_or_str(val.strip()) for val in value.split(",")]
    return _int_or_float_or_str(value.strip())


class _NamelistGroup:
    """Attribute-style view on the items of one namelist group."""

    def __init__(self, group_dict: dict[str, NamelistValue]) -> None:
        self._data = group_dict

    def __getattr__(self, name: str) -> NamelistValue:
        """Return a group item as ``group.name``."""
        if name.startswith("_"):
            return object.__getattribute__(self, name)
        if name in self._data:
            return self._data[name]
        raise AttributeError(f'Can\'t find variable "{name}" in namelist group')

    def __getitem__(self, name: str) -> NamelistValue:
        """Return a group item as ``group["name"]``."""
        return self._data[name]

    def __setattr__(self, name: str, value: NamelistValue) -> None:
        """Set a group item as ``group.name = value``."""
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            self._data[name] = value

    def __repr__(self) -> str:
        """Return the representation of the underlying dictionary."""
        return repr(self._data)

    def keys(self) -> KeysView[str]:
        """Return the item names of the group."""
        return self._data.keys()

    def items(self) -> ItemsView[str, NamelistValue]:
        """Return the ``(name, value)`` pairs of the group."""
        return self._data.items()

    def values(self) -> ValuesView[NamelistValue]:
        """Return the values of the group."""
        return self._data.values()

    def get(self, name: str, default: NamelistValue = None) -> NamelistValue:
        """Return a group item, or ``default`` if it is missing."""
        return self._data.get(name, default)


class Namelist:
    """MicroHH ``.ini`` file held in memory.

    Values are accessible as ``nl["grid"]["itot"]``,
    ``nl.get("grid", "itot", default=1)`` or ``nl.grid.itot``.

    Args:
        namelist_file: Path to the ``.ini`` file.
        ducktype: Convert values to int, float, str or lists of those. If
            False, all values are kept as raw strings.
    """

    def __init__(self, namelist_file: Union[str, Path], ducktype: bool = True) -> None:
        self.groups: dict[str, dict[str, NamelistValue]] = {}
        current_group: Optional[str] = None

        with Path(namelist_file).open() as f:
            for line in f:
                lstrip = line.strip()
                if len(lstrip) == 0 or lstrip[0] == "#":
                    continue
                if lstrip[0] == "[" and lstrip[-1] == "]":
                    current_group = lstrip[1:-1]
                    self.groups[current_group] = {}
                elif "=" in line:
                    if current_group is None:
                        raise ValueError(
                            f"Value outside of a group in {namelist_file}: {lstrip}"
                        )
                    var_name = lstrip.split("=")[0].strip()
                    value: NamelistValue = lstrip.split("=")[1]
                    if ducktype:
                        value = _convert_value(value)
                    self.groups[current_group][var_name] = value

    def __getitem__(self, name: str) -> dict[str, NamelistValue]:
        """Return a group dictionary as ``nl["group"]``."""
        if name in self.groups:
            return self.groups[name]
        raise KeyError(f'Can\'t find group "{name}" in .ini file')

    def __getattr__(self, name: str) -> _NamelistGroup:
        """Return a group as ``nl.group``."""
        if name == "groups":
            return object.__getattribute__(self, "groups")
        if name in self.groups:
            return _NamelistGroup(self.groups[name])
        raise AttributeError(f'Can\'t find group "{name}" in .ini file')

    def __repr__(self) -> str:
        """Return the list of available groups."""
        return "Available groups:\n{}".format(", ".join(self.groups.keys()))

    def get(
        self,
        group: str,
        variable: Optional[str] = None,
        default: NamelistValue = None,
    ) -> NamelistValue:
        """Return a value or group, or ``default`` if it is missing.

        Args:
            group: Group name.
            variable: Variable name. If None, the whole group dictionary is
                returned.
            default: Value returned if the group or variable does not exist.
        """
        if variable is None:
            return self.groups.get(group, default)
        if group in self.groups:
            return self.groups[group].get(variable, default)
        return default

    def set_value(self, group: str, variable: str, value: NamelistValue) -> None:
        """Set a value, creating the group or variable if it does not exist."""
        if group not in self.groups:
            self.groups[group] = {}
        self.groups[group][variable] = value

    def remove_value(self, group: str, variable: Optional[str] = None) -> None:
        """Remove a value, or the whole group if ``variable`` is None."""
        if group in self.groups:
            if variable is None:
                self.groups.pop(group)
            else:
                self.groups[group].pop(variable, None)

    def save(
        self, namelist_file: Union[str, Path], allow_overwrite: bool = False
    ) -> None:
        """Write the namelist to an ``.ini`` file.

        Args:
            namelist_file: Output path.
            allow_overwrite: Overwrite ``namelist_file`` if it exists.

        Raises:
            FileExistsError: If the file exists and ``allow_overwrite`` is False.
        """
        namelist_file = Path(namelist_file)
        if namelist_file.exists() and not allow_overwrite:
            raise FileExistsError(f'.ini file "{namelist_file}" already exists!')

        with namelist_file.open("w") as f:
            for group, items in self.groups.items():
                f.write(f"[{group}]\n")
                for variable, value in items.items():
                    if isinstance(value, list):
                        value = ",".join(str(v) for v in value)
                    elif isinstance(value, bool):
                        value = "1" if value else "0"
                    f.write(f"{variable}={value}\n")
                f.write("\n")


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


class NcFileWriter:
    """NetCDF file with one variable and its coordinate variables.

    A dimension given as an empty list is created unlimited and its coordinate
    has to be filled by the caller. The ``time`` coordinate is never filled.

    Args:
        grid: Grid of the run, used to fill the coordinates.
        filename: Output NetCDF path.
        varname: Name of the data variable.
        dimensions: Dimension names mapped to the grid indices to write.
        precision: ``"single"``, ``"double"``, or None/empty for the run
            precision.
        compression: Enable zlib compression of the data variable.
    """

    _ORDERED_DIMS = ("time", "z", "zh", "y", "yh", "x", "xh")

    def __init__(
        self,
        grid: Grid,
        filename: Union[str, Path],
        varname: str,
        dimensions: dict[str, Union[range, list[int]]],
        precision: Optional[str] = "",
        compression: bool = True,
    ) -> None:
        self.ncfile = netCDF4.Dataset(filename, "w", clobber=True)
        if not precision:
            nc_type = f"f{grid.dtype.itemsize}"
        elif precision == "single":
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
            varname, nc_type, ordered, zlib=compression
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
    if mode not in ("xy", "xz", "yz"):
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


def run_workers(
    worker: Callable[[tuple[list[str], ConfigT]], None],
    variables: list[str],
    config: ConfigT,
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
