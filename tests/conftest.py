"""Fixtures shared by the tests."""

from pathlib import Path
from typing import Protocol

import numpy as np
import pytest
import xarray as xr

import microhh_processing_chain.initialisation as init

LIBRARY_TRACERS = (
    "ch4_leak_ground",
    "ch4_valve_1m",
    "ch4_valve_2m",
    "ch4_valve_5m",
    "ch4_valve_10m",
    "ch4_shaft_25m",
    "ch4_shaft_50m",
)
LIBRARY_SOURCE_Y0 = (6.0, 6.0, 6.0, 12.0, 12.0, 18.0, 18.0)
LIBRARY_SOURCE_Z0 = (0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0)
LIBRARY_NX = LIBRARY_NY = 12
LIBRARY_DX = 2.0
LIBRARY_SNAPSHOTS = np.arange(0.0, 601.0, 60.0)


class LibraryCaseFactory(Protocol):
    """Signature of the :func:`make_library_case` factory."""

    def __call__(
        self,
        *,
        swvmr: object = ...,
        starttime: int = ...,
        statistics: tuple[tuple[int, np.ndarray], ...] = ...,
        source: tuple[str, ...] = ...,
        time: tuple[str, ...] = ...,
    ) -> init.Case:
        """Create the case."""
        ...


def _join(values: object) -> str:
    return ",".join(str(value) for value in np.atleast_1d(np.asarray(values)))


def write_statistics(path: Path, times: np.ndarray, u_offset: float = 0.0) -> None:
    """Write a statistics file whose mean wind is u = z + t / 100 + u_offset."""
    z = np.array([0.5, 1.5, 3.5, 7.5, 15.5, 31.5, 63.5])
    root = xr.Dataset(coords={"time": ("time", times), "z": ("z", z)})
    u = z[None, :] + times[:, None] / 100.0 + u_offset
    group = xr.Dataset(
        {
            "u": (("time", "z"), u.astype("float32")),
            "v": (("time", "z"), np.full(u.shape, -0.5, dtype="float32")),
        }
    )
    xr.DataTree.from_dict({"/": root, "/default": group}).to_netcdf(path)


@pytest.fixture
def make_library_case(tmp_path: Path) -> LibraryCaseFactory:
    """Return a factory of case directories laid out like a plume-library run.

    A case has seven CH4 tracers, one per point source of 1 kg s-1, and one
    statistics file per leg. ``source`` and ``time`` are further lines of the
    ``[source]`` and ``[time]`` groups of its ``.ini`` file.
    """

    def factory(
        *,
        swvmr: object = ("False",) * len(LIBRARY_TRACERS),
        starttime: int = 0,
        statistics: tuple[tuple[int, np.ndarray], ...] = ((0, LIBRARY_SNAPSHOTS),),
        source: tuple[str, ...] = (),
        time: tuple[str, ...] = (),
    ) -> init.Case:
        directory = tmp_path / "lib.cbl_weak_u5_0_z0_01"
        directory.mkdir()
        count = len(LIBRARY_TRACERS)
        lines = [
            "[master]",
            "npx=1",
            "npy=1",
            "",
            "[grid]",
            f"itot={LIBRARY_NX}",
            f"jtot={LIBRARY_NY}",
            "ktot=8",
            f"xsize={LIBRARY_NX * LIBRARY_DX}",
            f"ysize={LIBRARY_NY * LIBRARY_DX}",
            "zsize=64.0",
            "",
            "[time]",
            f"starttime={starttime}",
            "endtime=600.0",
            *time,
            "",
            "[source]",
            "swtimedep_location=0",
            "swtimedep_strength=0",
            "swsource=1",
            f"sourcelist={_join(LIBRARY_TRACERS)}",
            f"source_x0={_join(np.full(count, 4.0))}",
            f"source_y0={_join(LIBRARY_SOURCE_Y0)}",
            f"source_z0={_join(LIBRARY_SOURCE_Z0)}",
            f"sigma_x={_join(np.full(count, 0.5))}",
            f"sigma_y={_join(np.full(count, 0.5))}",
            f"sigma_z={_join(np.full(count, 0.25))}",
            f"strength={_join(np.full(count, 1.0))}",
            f"swvmr={_join(swvmr)}",
            *source,
            "",
        ]
        (directory / "lib.ini").write_text("\n".join(lines))
        for leg_start, times in statistics:
            write_statistics(directory / f"lib.default.{leg_start:07d}.nc", times)
        return init.read_case(directory)

    return factory
