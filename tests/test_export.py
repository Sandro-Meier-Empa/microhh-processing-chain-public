"""Tests for the PlumeColumn export on library-style MicroHH cases."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import microhh_processing_chain.initialisation as init
from microhh_processing_chain import io, sources
from microhh_processing_chain.export import export_plume_column

TRACERS = (
    "ch4_leak_ground",
    "ch4_valve_1m",
    "ch4_valve_2m",
    "ch4_valve_5m",
    "ch4_valve_10m",
    "ch4_shaft_25m",
    "ch4_shaft_50m",
)
SOURCE_Y0 = (6.0, 6.0, 6.0, 12.0, 12.0, 18.0, 18.0)
SOURCE_Z0 = (0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0)
NX = NY = 12
DX = 2.0
SNAPSHOTS = np.arange(0.0, 601.0, 60.0)
START_TIME = "2000-01-01T00:00:00"


def _join(values: object) -> str:
    return ",".join(str(value) for value in np.atleast_1d(np.asarray(values)))


def _write_statistics(path: Path, times: np.ndarray, u_offset: float = 0.0) -> None:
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


def make_library_case(
    tmp_path: Path,
    *,
    swvmr: object = ("False",) * len(TRACERS),
    starttime: int = 0,
    statistics: tuple[tuple[int, np.ndarray], ...] = ((0, SNAPSHOTS),),
) -> init.Case:
    """Create a case directory laid out like a plume-library release run.

    Seven CH4 tracers, one per point source of 1 kg s-1, with one column
    cross-section file per tracer and one statistics file per leg.
    """
    directory = tmp_path / "lib.cbl_weak_u5_0_z0_01"
    directory.mkdir()
    count = len(TRACERS)
    lines = [
        "[master]",
        "npx=1",
        "npy=1",
        "",
        "[grid]",
        f"itot={NX}",
        f"jtot={NY}",
        "ktot=8",
        f"xsize={NX * DX}",
        f"ysize={NY * DX}",
        "zsize=64.0",
        "",
        "[time]",
        f"starttime={starttime}",
        "endtime=600.0",
        "",
        "[source]",
        "swtimedep_location=0",
        "swtimedep_strength=0",
        "swsource=1",
        f"sourcelist={_join(TRACERS)}",
        f"source_x0={_join(np.full(count, 4.0))}",
        f"source_y0={_join(SOURCE_Y0)}",
        f"source_z0={_join(SOURCE_Z0)}",
        f"sigma_x={_join(np.full(count, 0.5))}",
        f"sigma_y={_join(np.full(count, 0.5))}",
        f"sigma_z={_join(np.full(count, 0.25))}",
        f"strength={_join(np.full(count, 1.0))}",
        f"swvmr={_join(swvmr)}",
        "",
    ]
    (directory / "lib.ini").write_text("\n".join(lines))

    centres = (np.arange(NX) + 0.5) * DX
    for index, tracer in enumerate(TRACERS):
        column = np.zeros((SNAPSHOTS.size, NY, NX), dtype="float32")
        # A different, growing column per tracer keeps the files apart.
        column[:, index + 1, 3:] = (index + 1) * 1e-4 * (1.0 + SNAPSHOTS[:, None] / 600)
        xr.Dataset(
            {f"{tracer}_path": (("time", "y", "x"), column)},
            coords={
                "time": ("time", SNAPSHOTS.astype("float32")),
                "y": ("y", centres.astype("float32")),
                "x": ("x", centres.astype("float32")),
            },
        ).to_netcdf(directory / f"{tracer}_path.xy.nc")

    for leg_start, times in statistics:
        _write_statistics(directory / f"lib.default.{leg_start:07d}.nc", times)
    return init.read_case(directory)


@pytest.mark.parametrize("spelling", ["False", "false", "0"])
def test_export_library_style_ini(tmp_path: Path, spelling: str) -> None:
    """A library .ini spells the mass-source switch as text for every source."""
    case = make_library_case(tmp_path, swvmr=(spelling,) * len(TRACERS))
    index = 4
    exported = export_plume_column(
        case,
        TRACERS[index],
        source_index=index,
        times=slice(120.0, None),
        start_time=START_TIME,
        output_path=False,
    )

    assert exported["column"].dims == ("time", "y", "x")
    assert exported["column"].attrs["units"] == "kg m-2"
    assert exported.sizes == {"time": 9, "y": NY, "x": NX}
    assert exported["simulation_time"].values.tolist() == SNAPSHOTS[2:].tolist()
    # Mass sources of 1 kg s-1: the rate must not be read as kmol s-1.
    assert exported["emission_rate"].attrs["units"] == "kg s-1"
    assert np.allclose(exported["emission_rate"], 1.0)
    assert exported.attrs["case_id"] == "lib.cbl_weak_u5_0_z0_01"
    assert exported.attrs["source_id"] == f"lib.cbl_weak_u5_0_z0_01:{TRACERS[index]}"
    assert exported.attrs["gas"] == "CH4"
    assert exported.attrs["source_index"] == index
    assert exported.attrs["source_x"] == 4.0
    assert exported.attrs["source_y"] == SOURCE_Y0[index]
    assert exported.attrs["source_z"] == SOURCE_Z0[index]
    assert exported.attrs["emission_rate_is_constant"] == 1
    assert exported.attrs["reference_time"] == "2000-01-01T00:00:00Z"
    # The column of this tracer, not of a neighbour.
    assert float(exported["column"].isel(time=0, y=index + 1, x=5)) == pytest.approx(
        (index + 1) * 1e-4 * 1.2
    )
    # Mean wind at the source height (10 m), from u = z + t / 100.
    assert np.allclose(exported["wind_u"], 10.0 + SNAPSHOTS[2:] / 100.0, atol=1e-5)
    assert np.allclose(exported["wind_v"], -0.5)


def test_exported_library_file_follows_the_spectra_contract(tmp_path: Path) -> None:
    """The written file passes SPECTRA's own PlumeColumn validator."""
    spectra_io = pytest.importorskip("spectra.plume.io")
    case = make_library_case(tmp_path)
    path = tmp_path / "out" / "plume.plumecolumn.nc"
    export_plume_column(
        case, TRACERS[0], source_index=0, start_time=START_TIME, output_path=path
    )
    with spectra_io.open_plume_column(path) as plume:
        assert plume.attrs["case_id"] == "lib.cbl_weak_u5_0_z0_01"
        assert plume["emission_rate"].values.tolist() == [1.0] * SNAPSHOTS.size


def test_export_refuses_a_volume_mixing_ratio_source(tmp_path: Path) -> None:
    swvmr = ["False"] * len(TRACERS)
    swvmr[2] = "True"
    case = make_library_case(tmp_path, swvmr=swvmr)
    with pytest.raises(ValueError, match="volume mixing ratio"):
        export_plume_column(
            case, TRACERS[2], source_index=2, start_time=START_TIME, output_path=False
        )


def test_wind_spans_restarted_statistics(tmp_path: Path) -> None:
    """A restart rewrites starttime; snapshots of earlier legs keep their wind."""
    first = np.arange(0.0, 301.0, 60.0)
    second = np.arange(300.0, 601.0, 60.0)
    case = make_library_case(
        tmp_path, starttime=300, statistics=((0, first), (300, second))
    )
    assert case.statistics_file_path.name == "lib.default.0000300.nc"

    exported = export_plume_column(
        case, TRACERS[1], source_index=1, start_time=START_TIME, output_path=False
    )
    assert exported.sizes["time"] == SNAPSHOTS.size
    assert np.allclose(exported["wind_u"], 1.0 + SNAPSHOTS / 100.0, atol=1e-5)
    assert (
        '"lib.default.0000000.nc", "lib.default.0000300.nc"'
        in (exported.attrs["source_files"])
    )


def test_statistics_profiles_keep_the_later_leg_at_a_shared_time(
    tmp_path: Path,
) -> None:
    case = make_library_case(tmp_path, statistics=())
    _write_statistics(case.directory / "lib.default.0000000.nc", np.array([0.0, 60.0]))
    _write_statistics(
        case.directory / "lib.default.0000060.nc",
        np.array([60.0, 120.0]),
        u_offset=5.0,
    )
    assert [path.name for path in io.statistics_file_paths(case)] == [
        "lib.default.0000000.nc",
        "lib.default.0000060.nc",
    ]
    profiles = io.open_statistics_profiles(case)
    assert profiles["time"].values.tolist() == [0.0, 60.0, 120.0]
    lowest = profiles["u"].isel(z=0).values
    assert np.allclose(lowest, [0.5, 0.5 + 0.6 + 5.0, 0.5 + 1.2 + 5.0])


def test_export_without_statistics_names_the_missing_files(tmp_path: Path) -> None:
    case = make_library_case(tmp_path, statistics=())
    with pytest.raises(FileNotFoundError, match=r"lib\.default\.\*\.nc"):
        export_plume_column(
            case, TRACERS[0], source_index=0, start_time=START_TIME, output_path=False
        )


@pytest.mark.parametrize("spelling", ["False", "false", "0"])
def test_get_source_strength_string_booleans(tmp_path: Path, spelling: str) -> None:
    case = make_library_case(tmp_path, swvmr=(spelling,) * len(TRACERS))
    strengths = sources.get_source_strength(case, to_unit="kg/s")
    assert strengths.tolist() == [1.0] * len(TRACERS)


def test_config_bool_reads_text_switches(tmp_path: Path) -> None:
    case = make_library_case(tmp_path, swvmr=("true", "False", "1", "0", "on", "no", 0))
    assert case.config_bool_list("source", "swvmr") == [
        True,
        False,
        True,
        False,
        True,
        False,
        False,
    ]
    assert case.config_bool_list("source", "swtimedep_strength") == [False]
    assert case.config_bool_list("source", "absent", default=True) == [True]
    assert case.config_bool("source", "swtimedep_strength", True) is False
    assert case.config_bool("source", "absent", True) is True
    with pytest.raises(ValueError, match="config_bool_list"):
        case.config_bool("source", "swvmr", False)
    with pytest.raises(ValueError, match="no '\\[source\\] absent'"):
        case.config_bool_list("source", "absent")


def test_config_bool_rejects_values_that_are_no_switch(tmp_path: Path) -> None:
    case = make_library_case(tmp_path, swvmr=("maybe",) * len(TRACERS))
    with pytest.raises(ValueError, match="as a boolean"):
        case.config_bool_list("source", "swvmr")
