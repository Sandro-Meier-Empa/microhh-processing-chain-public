"""Tests for the input and output helpers."""

from pathlib import Path

import netCDF4
import numpy as np
import pytest
import xarray as xr
from conftest import LIBRARY_SNAPSHOTS, LibraryCaseFactory, write_statistics

import microhh_processing_chain.initialisation as init
from microhh_processing_chain import binary_output, io
from microhh_processing_chain.namelist import Namelist

ITOT, JTOT, KTOT = 4, 3, 2
GRID = {
    "x": np.arange(ITOT) * 10.0 + 5.0,
    "xh": np.arange(ITOT) * 10.0,
    "y": np.arange(JTOT) * 20.0 + 10.0,
    "yh": np.arange(JTOT) * 20.0,
    "z": np.array([25.0, 75.0]),
    "zh": np.array([0.0, 50.0]),
}


def _make_case(directory: Path, iotimeprec: int = 0) -> init.Case:
    """Create a case with a namelist and a single-precision grid file."""
    (directory / "test.ini").write_text(
        "\n".join(
            [
                "[grid]",
                f"itot={ITOT}",
                f"jtot={JTOT}",
                f"ktot={KTOT}",
                "swspatialorder=2",
                "[time]",
                "starttime=0",
                "endtime=60",
                f"iotimeprec={iotimeprec}",
                "[dump]",
                "sampletime=60",
                "dumplist=u,w,th",
                "[cross]",
                "sampletime=60",
                "crosslist=u,th,ch4_path",
                "xy=10,60",
                "xz=10",
                "yz=10",
                "",
            ]
        )
    )
    data = np.concatenate([GRID[k] for k in ("x", "xh", "y", "yh", "z", "zh")])
    data.astype(np.float32).tofile(directory / "grid.0000000")

    case = init.Case("test", "")
    case.directory = directory
    case.config = Namelist(directory / "test.ini")
    return case


def _write_raw(directory: Path, name: str, size: int, seed: int) -> np.ndarray:
    """Write a raw single-precision file with random values and return them."""
    values = np.random.default_rng(seed).random(size, dtype=np.float32)
    values.tofile(directory / name)
    return values


def test_read_cross_section_xy_levels(tmp_path: Path) -> None:
    case = _make_case(tmp_path)
    raw = {
        (index, time): _write_raw(
            tmp_path, f"u.xy.100.{index:05d}.{time:07d}", JTOT * ITOT, 10 * index + time
        )
        for index in (0, 1)
        for time in (0, 60)
    }

    data = io.read_cross_section(case, "u", 60)

    assert data.name == "u"
    assert data.dims == ("z", "y", "xh")
    assert data.dtype == np.float32
    assert float(data["time"]) == 60.0
    np.testing.assert_array_equal(data["z"], GRID["z"])
    np.testing.assert_array_equal(data["y"], GRID["y"])
    np.testing.assert_array_equal(data["xh"], GRID["xh"])
    assert data["z"].attrs["units"] == "m"
    for k, index in enumerate((0, 1)):
        np.testing.assert_array_equal(data[k], raw[index, 60].reshape(JTOT, ITOT))


@pytest.mark.parametrize(
    ("variable", "mode", "halflevel", "indices", "size", "dims"),
    [
        ("th", "xy", "000", (1,), JTOT * ITOT, ("z", "y", "x")),
        ("th", "xz", "000", (0, 2), KTOT * ITOT, ("z", "y", "x")),
        ("u", "yz", "100", (1, 3), KTOT * JTOT, ("z", "y", "xh")),
        ("w", "xz", "001", (1,), KTOT * ITOT, ("zh", "y", "x")),
        ("ch4_path", "xy", "000", (None,), JTOT * ITOT, ("y", "x")),
    ],
)
def test_read_cross_section_matches_converted_file(
    tmp_path: Path,
    variable: str,
    mode: str,
    halflevel: str,
    indices: tuple,
    size: int,
    dims: tuple[str, ...],
) -> None:
    case = _make_case(tmp_path)
    for time in (0, 60):
        for index in indices:
            tag = halflevel if index is None else f"{halflevel}.{index:05d}"
            _write_raw(tmp_path, f"{variable}.{mode}.{tag}.{time:07d}", size, time)

    data = io.read_cross_section(case, variable, 60, mode=mode)
    binary_output.convert_cross_sections(
        tmp_path, "test.ini", variables=variable, modes=[mode], precision=None
    )

    assert data.dims == dims
    with xr.open_dataset(tmp_path / f"{variable}.{mode}.nc", decode_times=False) as ds:
        xr.testing.assert_equal(data, ds[variable].sel(time=60))


def test_read_cross_section_uses_iotimeprec(tmp_path: Path) -> None:
    case = _make_case(tmp_path, iotimeprec=-1)
    raw = _write_raw(tmp_path, "ch4_path.xy.000.0000005", JTOT * ITOT, 0)

    data = io.read_cross_section(case, "ch4_path", 0.5)

    assert float(data["time"]) == 0.5
    np.testing.assert_array_equal(data, raw.reshape(JTOT, ITOT))


def test_read_cross_section_errors(tmp_path: Path) -> None:
    case = _make_case(tmp_path)
    _write_raw(tmp_path, "u.xy.100.00000.0000000", JTOT * ITOT, 0)
    _write_raw(tmp_path, "th.xy.000.00000.0000000", JTOT * ITOT - 1, 0)

    with pytest.raises(FileNotFoundError, match=r"u\.xy\.\*\.0000060"):
        io.read_cross_section(case, "u", 60)
    with pytest.raises(FileNotFoundError):
        io.read_cross_section(case, "u", 0, mode="xz")
    with pytest.raises(ValueError, match="mode"):
        io.read_cross_section(case, "u", 0, mode="zz")
    with pytest.raises(EOFError):
        io.read_cross_section(case, "th", 0)


@pytest.mark.parametrize(
    ("variable", "dims"),
    [
        ("u", ("z", "y", "xh")),
        ("w", ("zh", "y", "x")),
        ("th", ("z", "y", "x")),
    ],
)
def test_read_3d_field_matches_converted_file(
    tmp_path: Path, variable: str, dims: tuple[str, ...]
) -> None:
    case = _make_case(tmp_path)
    raw = {
        time: _write_raw(tmp_path, f"{variable}.{time:07d}", KTOT * JTOT * ITOT, time)
        for time in (0, 60)
    }

    data = io.read_3d_field(case, variable, 60)
    binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables=variable, precision=None
    )

    assert data.name == variable
    assert data.dims == dims
    assert data.dtype == np.float32
    np.testing.assert_array_equal(data, raw[60].reshape(KTOT, JTOT, ITOT))
    with xr.open_dataset(tmp_path / f"{variable}.nc", decode_times=False) as ds:
        xr.testing.assert_equal(data, ds[variable].sel(time=60))


def test_read_3d_field_errors(tmp_path: Path) -> None:
    case = _make_case(tmp_path)
    _write_raw(tmp_path, "th.0000000", KTOT * JTOT * ITOT - 1, 0)

    with pytest.raises(FileNotFoundError):
        io.read_3d_field(case, "th", 60)
    with pytest.raises(EOFError):
        io.read_3d_field(case, "th", 0)


@pytest.mark.parametrize("soil", [False, True])
def test_open_initial_cond_with_soil_levels(tmp_path: Path, soil: bool) -> None:
    # Regression: the "z" of the soil group clashed with the one of the root group.
    case = init.Case("test", "soil")
    case.directory = tmp_path
    path = case.initial_conditions_file_path
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("z", 5)
        ds.createVariable("z", "f8", ("z",))[:] = np.arange(5)
        init_group = ds.createGroup("init")
        init_group.createVariable("thl", "f8", ("z",))[:] = 300.0
        if soil:
            group = ds.createGroup("soil")
            group.createDimension("z", 4)
            group.createVariable("z", "f8", ("z",))[:] = np.arange(4)
            group.createVariable("t_soil", "f8", ("z",))[:] = 280.0

    tree = io.open_initial_cond(case)

    np.testing.assert_array_equal(tree["/init/thl"].values, np.full(5, 300.0))
    if soil:
        assert tree["/soil/t_soil"].dims == ("z_soil",)
        np.testing.assert_array_equal(tree["/soil/z_soil"].values, np.arange(4))
    # The file can be written again once the tree is closed.
    tree.close()
    with netCDF4.Dataset(path, "a") as ds:
        ds.title = "changed"


def test_statistics_profiles_span_a_restarted_run(
    make_library_case: LibraryCaseFactory,
) -> None:
    """A restart rewrites starttime; the profiles of earlier legs are kept."""
    first = np.arange(0.0, 301.0, 60.0)
    second = np.arange(300.0, 601.0, 60.0)
    case = make_library_case(starttime=300, statistics=((0, first), (300, second)))
    assert case.statistics_file_path.name == "lib.default.0000300.nc"

    profiles = io.open_statistics_profiles(case)

    np.testing.assert_array_equal(profiles["time"], LIBRARY_SNAPSHOTS)
    # u = z + t / 100 at the level z = 1.5 m.
    np.testing.assert_allclose(
        profiles["u"].sel(z=1.5), 1.5 + LIBRARY_SNAPSHOTS / 100.0, atol=1e-5
    )


def test_statistics_profiles_keep_the_later_leg_at_a_shared_time(
    make_library_case: LibraryCaseFactory,
) -> None:
    case = make_library_case(statistics=())
    write_statistics(case.directory / "lib.default.0000000.nc", np.array([0.0, 60.0]))
    write_statistics(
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


def test_statistics_profiles_name_the_missing_files(
    make_library_case: LibraryCaseFactory,
) -> None:
    case = make_library_case(statistics=())
    with pytest.raises(FileNotFoundError, match=r"lib\.default\.\*\.nc"):
        io.open_statistics_profiles(case)
