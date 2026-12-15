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
"""Read, edit and write MicroHH ``.ini`` namelists.

Adapted from ``python/microhh_tools.py`` of MicroHH
(https://github.com/microhh/microhh).
"""

from collections.abc import ItemsView, KeysView, ValuesView
from pathlib import Path
from typing import Any, Optional, Union

# Namelist values are duck-typed from the INI text: int, float, str or a list
# of those. Callers rely on that dynamic typing (arithmetic on grid sizes,
# string checks on switches), so the value type is deliberately open.
NamelistValue = Any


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
