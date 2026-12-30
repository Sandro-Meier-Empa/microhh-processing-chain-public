"""Tests for reading MicroHH binary output and converting it to NetCDF."""

import logging
import struct
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import xarray as xr

from microhh_processing_chain import binary_output
from microhh_processing_chain.enums import Precision

ITOT, JTOT, KTOT = 4, 3, 2


def _write_grid(directory: Path, dtype: type = np.float64) -> dict[str, np.ndarray]:
    """Write a grid.0000000 file and return its coordinates."""
    dim = {
        "x": np.arange(ITOT) * 10.0 + 5.0,
        "xh": np.arange(ITOT) * 10.0,
        "y": np.arange(JTOT) * 20.0 + 10.0,
        "yh": np.arange(JTOT) * 20.0,
        "z": np.array([25.0, 75.0]),
        "zh": np.array([0.0, 50.0]),
    }
    data = np.concatenate([dim[k] for k in ("x", "xh", "y", "yh", "z", "zh")])
    data.astype(dtype).tofile(directory / "grid.0000000")
    return dim


def _write_case(directory: Path, endtime: int = 60) -> None:
    """Write a minimal namelist and grid for the conversion tests."""
    (directory / "test.ini").write_text(
        "\n".join(
            [
                "[grid]",
                f"itot={ITOT}",
                f"jtot={JTOT}",
                f"ktot={KTOT}",
                "swspatialorder=2",
                "",
                "[time]",
                "starttime=0",
                f"endtime={endtime}",
                "",
                "[dump]",
                "swdump=1",
                "sampletime=60",
                "dumplist=u,th",
                "",
                "[cross]",
                "swcross=1",
                "sampletime=60",
                "crosslist=th,ch4_path",
                "xz=10",
                "",
            ]
        )
    )
    _write_grid(directory)


@pytest.mark.parametrize(("dtype", "prec"), [(np.float64, "d"), (np.float32, "f")])
def test_grid_detects_precision(tmp_path: Path, dtype: type, prec: str) -> None:
    dim = _write_grid(tmp_path, dtype)

    grid = binary_output.Grid(ITOT, JTOT, KTOT, filename=tmp_path / "grid.0000000")

    assert grid.prec == prec
    assert grid.dtype == np.dtype(dtype)
    for key in ("x", "xh", "y", "yh", "z"):
        np.testing.assert_allclose(grid.dim[key], dim[key])
    # Top half level of a 2nd-order grid mirrors the last half level about z.
    np.testing.assert_allclose(grid.dim["zh"], [0.0, 50.0, 100.0])


def test_binary_reader_reads_sequentially(tmp_path: Path) -> None:
    _write_grid(tmp_path)
    grid = binary_output.Grid(ITOT, JTOT, KTOT, filename=tmp_path / "grid.0000000")
    np.arange(5, dtype=np.float64).tofile(tmp_path / "field")

    reader = binary_output.BinaryReader(grid, tmp_path / "field")

    np.testing.assert_array_equal(reader.read(2), [0, 1])
    np.testing.assert_array_equal(reader.read(3), [2, 3, 4])
    with pytest.raises(EOFError):
        reader.read(1)
    with pytest.raises(FileNotFoundError):
        binary_output.BinaryReader(grid, tmp_path / "missing")


def test_get_cross_indices(tmp_path: Path) -> None:
    for index in (3, 1):
        for time in (0, 60):
            (tmp_path / f"w.xz.001.{index:05d}.{time:07d}").touch()

    indices, halflevel = binary_output.get_cross_indices("w", "xz", tmp_path)

    assert indices == [1, 3]
    assert halflevel == "001"
    with pytest.raises(FileNotFoundError):
        binary_output.get_cross_indices("w", "xy", tmp_path)
    with pytest.raises(ValueError, match="mode"):
        binary_output.get_cross_indices("w", "zz", tmp_path)


def test_convert_cross_sections_xz_and_surface(tmp_path: Path) -> None:
    _write_case(tmp_path)
    rng = np.random.default_rng(0)
    xz = {
        (index, time): rng.random(KTOT * ITOT) for index in (0, 2) for time in (0, 60)
    }
    for (index, time), values in xz.items():
        values.tofile(tmp_path / f"th.xz.000.{index:05d}.{time:07d}")
    path = {time: rng.random(JTOT * ITOT) for time in (0, 60)}
    for time, values in path.items():
        values.tofile(tmp_path / f"ch4_path.xy.000.{time:07d}")

    binary_output.convert_cross_sections(tmp_path, "test.ini", precision="double")

    with xr.open_dataset(tmp_path / "th.xz.nc", decode_times=False) as ds:
        assert ds["th"].dims == ("time", "z", "y", "x")
        np.testing.assert_allclose(ds["time"], [0, 60])
        np.testing.assert_allclose(ds["y"], [10.0, 50.0])
        for k, index in enumerate((0, 2)):
            for t, time in enumerate((0, 60)):
                np.testing.assert_allclose(
                    ds["th"][t, :, k, :], xz[index, time].reshape(KTOT, ITOT)
                )
    # The vertical integral only exists at the surface, so xy is added.
    with xr.open_dataset(tmp_path / "ch4_path.xy.nc", decode_times=False) as ds:
        assert ds["ch4_path"].dims == ("time", "y", "x")
        np.testing.assert_allclose(ds["ch4_path"][1], path[60].reshape(JTOT, ITOT))
    assert not (tmp_path / "th.xy.nc").exists()
    assert not (tmp_path / "ch4_path.xz.nc").exists()


def test_convert_cross_sections_respects_overwrite(tmp_path: Path) -> None:
    _write_case(tmp_path)
    np.ones(JTOT * ITOT).tofile(tmp_path / "ch4_path.xy.000.0000000")
    np.ones(JTOT * ITOT).tofile(tmp_path / "ch4_path.xy.000.0000060")
    target = tmp_path / "ch4_path.xy.nc"
    target.write_text("old")

    binary_output.convert_cross_sections(tmp_path, "test.ini", variables="ch4_path")
    assert target.read_text() == "old"

    binary_output.convert_cross_sections(
        tmp_path, "test.ini", variables="ch4_path", overwrite=True
    )
    with xr.open_dataset(target, decode_times=False) as ds:
        assert ds["ch4_path"].dtype == np.float32


@pytest.mark.parametrize("nprocs", [1, 2])
def test_convert_3d_fields(tmp_path: Path, nprocs: int) -> None:
    # endtime is beyond the last dump, so it is cut back to 60 s.
    _write_case(tmp_path, endtime=180)
    rng = np.random.default_rng(1)
    fields = {
        (var, time): rng.random(KTOT * JTOT * ITOT)
        for var in ("u", "th")
        for time in (0, 60)
    }
    for (var, time), values in fields.items():
        values.tofile(tmp_path / f"{var}.{time:07d}")

    binary_output.convert_3d_fields(
        tmp_path, "test.ini", precision=Precision.DOUBLE, nprocs=nprocs
    )

    with xr.open_dataset(tmp_path / "u.nc", decode_times=False) as ds:
        assert ds["u"].dims == ("time", "z", "y", "xh")
        np.testing.assert_allclose(ds["xh"], [0.0, 10.0, 20.0, 30.0])
    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        assert ds["th"].dims == ("time", "z", "y", "x")
        np.testing.assert_allclose(ds["time"], [0, 60])
        for t, time in enumerate((0, 60)):
            np.testing.assert_allclose(
                ds["th"][t], fields["th", time].reshape(KTOT, JTOT, ITOT)
            )


def _write_deep_case(directory: Path, ktot: int, endtime: int = 60) -> None:
    """Write a case with ``ktot`` levels, more than one chunk of a 3D field."""
    _write_case(directory, endtime=endtime)
    ini = directory / "test.ini"
    ini.write_text(ini.read_text().replace(f"ktot={KTOT}", f"ktot={ktot}"))
    x, y = np.arange(ITOT) * 10.0, np.arange(JTOT) * 20.0
    z = np.arange(ktot) * 5.0
    np.concatenate([x + 5.0, x, y + 10.0, y, z + 2.5, z]).tofile(
        directory / "grid.0000000"
    )


@pytest.mark.parametrize("kmax", [None, 35, 1])
def test_convert_3d_fields_in_slabs(tmp_path: Path, kmax: Optional[int]) -> None:
    # Neither 40 nor 35 levels are a multiple of the chunk depth.
    ktot = 40
    _write_deep_case(tmp_path, ktot)
    rng = np.random.default_rng(10)
    fields = rng.random((2, ktot, JTOT, ITOT))
    for values, time in zip(fields, (0, 60)):
        values.tofile(tmp_path / f"th.{time:07d}")

    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", precision="double", kmax=kmax
    )

    assert failed == []
    levels = ktot if kmax is None else kmax
    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        np.testing.assert_array_equal(ds["th"], fields[:, :levels])
        depth = min(binary_output.FIELD_CHUNK_LEVELS, levels)
        assert ds["th"].encoding["chunksizes"] == (1, depth, JTOT, ITOT)


def test_append_to_file_with_other_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ktot = 40
    _write_deep_case(tmp_path, ktot)
    rng = np.random.default_rng(11)
    fields = rng.random((3, ktot, JTOT, ITOT))
    for values, time in zip(fields, (0, 60, 120)):
        values.tofile(tmp_path / f"th.{time:07d}")
    with monkeypatch.context() as patch:
        patch.setattr(binary_output, "FIELD_CHUNK_LEVELS", 7)
        binary_output.convert_3d_fields(
            tmp_path, "test.ini", variables="th", precision="double"
        )

    _restart_case(tmp_path, starttime=60, endtime=120)
    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", precision="double", append=True
    )

    assert failed == []
    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        assert ds["th"].encoding["chunksizes"] == (1, 7, JTOT, ITOT)
        np.testing.assert_allclose(ds["time"], [0, 60, 120])
        np.testing.assert_array_equal(ds["th"], fields)


def test_more_variables_than_workers(tmp_path: Path) -> None:
    _write_case(tmp_path)
    variables = ("th", "qt", "co2", "ch4")
    fields = _write_fields(tmp_path, variables, (0, 60), seed=12)

    failed = binary_output.convert_3d_fields(
        tmp_path,
        "test.ini",
        variables=["th", "no", "qt", "co2", "o3", "ch4"],
        precision="double",
        nprocs=2,
    )

    assert failed == [tmp_path / "no.nc", tmp_path / "o3.nc"]
    for var in variables:
        with xr.open_dataset(tmp_path / f"{var}.nc", decode_times=False) as ds:
            np.testing.assert_allclose(
                ds[var][1], fields[var, 60].reshape(KTOT, JTOT, ITOT)
            )


def test_conversion_does_not_change_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    _write_case(case_dir)
    np.zeros(KTOT * JTOT * ITOT).tofile(case_dir / "th.0000000")
    monkeypatch.chdir(tmp_path)

    binary_output.convert_3d_fields(case_dir, "test.ini", variables="th")

    assert Path.cwd() == tmp_path
    assert (case_dir / "th.nc").exists()


@pytest.mark.parametrize(
    ("precision", "dtype"),
    [
        (Precision.SINGLE, np.float32),
        (Precision.DOUBLE, np.float64),
        (None, np.float64),
    ],
)
def test_convert_3d_fields_precision(
    tmp_path: Path, precision: Optional[Precision], dtype: type
) -> None:
    # The grid is written in double precision, so None keeps float64.
    _write_case(tmp_path)
    np.zeros(KTOT * JTOT * ITOT).tofile(tmp_path / "th.0000000")

    binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", precision=precision
    )

    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        assert ds["th"].dtype == dtype
        assert ds["z"].dtype == dtype


def test_convert_3d_fields_least_significant_digit(tmp_path: Path) -> None:
    _write_case(tmp_path)
    rng = np.random.default_rng(1)
    values = rng.normal(0.0, 3.0, KTOT * JTOT * ITOT)
    for time in (0, 60):
        values.tofile(tmp_path / f"th.{time:07d}")

    binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", least_significant_digit=3
    )

    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        stored = ds["th"].isel(time=0).values.ravel()
        # xarray moves the attribute to the encoding.
        assert ds["th"].encoding["least_significant_digit"] == 3
        # Values are rounded to multiples of 2**-10, the first power of two
        # that resolves 0.001.
        np.testing.assert_array_equal(stored * 1024, np.round(stored * 1024))
        assert np.abs(stored - values.astype(np.float32)).max() <= 0.5 / 1024
        assert not np.array_equal(stored, values.astype(np.float32))


def test_convert_3d_fields_rejects_unknown_precision(tmp_path: Path) -> None:
    _write_case(tmp_path)

    with pytest.raises(ValueError, match="quadruple"):
        binary_output.convert_3d_fields(tmp_path, "test.ini", precision="quadruple")


def _restart_case(directory: Path, starttime: int, endtime: int) -> None:
    """Move the time window of the namelist written by _write_case."""
    ini = directory / "test.ini"
    lines = ini.read_text().splitlines()
    lines = [
        f"starttime={starttime}"
        if line.startswith("starttime=")
        else f"endtime={endtime}"
        if line.startswith("endtime=")
        else line
        for line in lines
    ]
    ini.write_text("\n".join(lines) + "\n")


def _write_fields(
    directory: Path, variables: tuple[str, ...], times: tuple[int, ...], seed: int
) -> dict[tuple[str, int], np.ndarray]:
    """Write random 3D dumps and return them by (variable, time)."""
    rng = np.random.default_rng(seed)
    fields = {}
    for var in variables:
        for time in times:
            fields[var, time] = rng.random(KTOT * JTOT * ITOT)
            fields[var, time].tofile(directory / f"{var}.{time:07d}")
    return fields


@pytest.mark.parametrize("nprocs", [1, 2])
def test_convert_3d_fields_appends_restart(tmp_path: Path, nprocs: int) -> None:
    _write_case(tmp_path, endtime=60)
    fields = _write_fields(tmp_path, ("u", "th"), (0, 60), seed=2)
    binary_output.convert_3d_fields(tmp_path, "test.ini", precision="double")

    # Restart at 60 s in the same directory: the dump at 60 s exists already.
    fields.update(_write_fields(tmp_path, ("u", "th"), (120, 180), seed=3))
    _restart_case(tmp_path, starttime=60, endtime=180)
    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", precision="double", append=True, nprocs=nprocs
    )

    assert failed == []
    for var in ("u", "th"):
        with xr.open_dataset(tmp_path / f"{var}.nc", decode_times=False) as ds:
            np.testing.assert_allclose(ds["time"], [0, 60, 120, 180])
            for t, time in enumerate((0, 60, 120, 180)):
                np.testing.assert_allclose(
                    ds[var][t], fields[var, time].reshape(KTOT, JTOT, ITOT)
                )


def test_convert_3d_fields_appends_to_other_directory(tmp_path: Path) -> None:
    first = tmp_path / "first"
    restart = tmp_path / "restart"
    first.mkdir()
    restart.mkdir()
    _write_case(first, endtime=60)
    fields = _write_fields(first, ("th",), (0, 60), seed=4)
    binary_output.convert_3d_fields(
        first, "test.ini", variables="th", precision="double"
    )

    # A restart in a new directory holds the restart field and its new dumps.
    _write_case(restart)
    _restart_case(restart, starttime=60, endtime=120)
    fields["th", 60].tofile(restart / "th.0000060")
    fields.update(_write_fields(restart, ("th",), (120,), seed=5))
    failed = binary_output.convert_3d_fields(
        restart,
        "test.ini",
        variables="th",
        precision="double",
        output_directory=first,
        append=True,
    )

    assert failed == []
    assert not (restart / "th.nc").exists()
    with xr.open_dataset(first / "th.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 60, 120])
        np.testing.assert_allclose(
            ds["th"][2], fields["th", 120].reshape(KTOT, JTOT, ITOT)
        )


def test_convert_cross_sections_appends_restart(tmp_path: Path) -> None:
    _write_case(tmp_path, endtime=60)
    rng = np.random.default_rng(6)
    xz = {}
    path = {}

    def write(times: tuple[int, ...]) -> None:
        for time in times:
            for index in (0, 2):
                xz[index, time] = rng.random(KTOT * ITOT)
                xz[index, time].tofile(tmp_path / f"th.xz.000.{index:05d}.{time:07d}")
            path[time] = rng.random(JTOT * ITOT)
            path[time].tofile(tmp_path / f"ch4_path.xy.000.{time:07d}")

    write((0, 60))
    binary_output.convert_cross_sections(tmp_path, "test.ini", precision="double")
    write((120,))
    _restart_case(tmp_path, starttime=60, endtime=120)
    failed = binary_output.convert_cross_sections(
        tmp_path, "test.ini", precision="double", append=True
    )

    assert failed == []
    with xr.open_dataset(tmp_path / "th.xz.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 60, 120])
        for k, index in enumerate((0, 2)):
            np.testing.assert_allclose(
                ds["th"][2, :, k, :], xz[index, 120].reshape(KTOT, ITOT)
            )
    with xr.open_dataset(tmp_path / "ch4_path.xy.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 60, 120])
        np.testing.assert_allclose(ds["ch4_path"][2], path[120].reshape(JTOT, ITOT))


def test_append_creates_missing_file(tmp_path: Path) -> None:
    _write_case(tmp_path)
    _write_fields(tmp_path, ("th",), (0, 60), seed=7)

    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", append=True
    )

    assert failed == []
    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 60])


def test_append_and_overwrite_raise(tmp_path: Path) -> None:
    _write_case(tmp_path)

    with pytest.raises(ValueError, match="append"):
        binary_output.convert_3d_fields(
            tmp_path, "test.ini", append=True, overwrite=True
        )
    with pytest.raises(ValueError, match="append"):
        binary_output.convert_cross_sections(
            tmp_path, "test.ini", append=True, overwrite=True
        )


def test_append_to_mismatching_file_is_reported(tmp_path: Path) -> None:
    _write_case(tmp_path, endtime=60)
    _write_fields(tmp_path, ("th",), (0, 60, 120), seed=8)
    for index in (0, 2):
        for time in (0, 60, 120):
            np.ones(KTOT * ITOT).tofile(tmp_path / f"th.xz.000.{index:05d}.{time:07d}")
    binary_output.convert_3d_fields(tmp_path, "test.ini", variables="th", kmax=1)
    binary_output.convert_cross_sections(
        tmp_path, "test.ini", variables="th", indexes=[0]
    )

    _restart_case(tmp_path, starttime=60, endtime=120)
    failed_3d = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", append=True
    )
    failed_2d = binary_output.convert_cross_sections(
        tmp_path, "test.ini", variables="th", append=True
    )

    assert failed_3d == [tmp_path / "th.nc"]
    assert failed_2d == [tmp_path / "th.xz.nc"]
    # The existing files are left as they were.
    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 60])
    with xr.open_dataset(tmp_path / "th.xz.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 60])


def test_conversion_returns_failed_files(tmp_path: Path) -> None:
    _write_case(tmp_path)
    _write_fields(tmp_path, ("th",), (0, 60), seed=9)

    failed_3d = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables=["th", "qt"]
    )
    failed_2d = binary_output.convert_cross_sections(
        tmp_path, "test.ini", variables=["qt"]
    )

    assert failed_3d == [tmp_path / "qt.nc"]
    assert not (tmp_path / "qt.nc").exists()
    assert (tmp_path / "th.nc").exists()
    # qt has no cross-section in any mode, so both modes of the .ini fail.
    assert sorted(failed_2d) == [tmp_path / "qt.xy.nc", tmp_path / "qt.xz.nc"]


def test_failed_append_is_retried(tmp_path: Path) -> None:
    _write_case(tmp_path, endtime=60)
    fields = _write_fields(tmp_path, ("th",), (0, 60), seed=10)
    binary_output.convert_3d_fields(tmp_path, "test.ini", variables="th")

    # A truncated dump fails, and the time must not count as written.
    _restart_case(tmp_path, starttime=60, endtime=120)
    np.zeros(5).tofile(tmp_path / "th.0000120")
    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", precision="double", append=True
    )
    assert failed == [tmp_path / "th.nc"]

    fields.update(_write_fields(tmp_path, ("th",), (120,), seed=11))
    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", precision="double", append=True
    )

    assert failed == []
    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 60, 120])
        np.testing.assert_allclose(
            ds["th"][2], fields["th", 120].reshape(KTOT, JTOT, ITOT)
        )


def test_incomplete_cross_section_time_is_retried(tmp_path: Path) -> None:
    _write_case(tmp_path, endtime=60)
    for index in (0, 2):
        for time in (0, 60):
            np.ones(KTOT * ITOT).tofile(tmp_path / f"th.xz.000.{index:05d}.{time:07d}")
    binary_output.convert_cross_sections(tmp_path, "test.ini", variables="th")

    # Only the first index of 120 s exists yet.
    _restart_case(tmp_path, starttime=60, endtime=120)
    np.full(KTOT * ITOT, 2.0).tofile(tmp_path / "th.xz.000.00000.0000120")
    binary_output.convert_cross_sections(
        tmp_path, "test.ini", variables="th", append=True
    )
    np.full(KTOT * ITOT, 3.0).tofile(tmp_path / "th.xz.000.00002.0000120")
    binary_output.convert_cross_sections(
        tmp_path, "test.ini", variables="th", append=True
    )

    with xr.open_dataset(tmp_path / "th.xz.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 60, 120])
        np.testing.assert_allclose(ds["th"][2, :, 0, :], 2.0)
        np.testing.assert_allclose(ds["th"][2, :, 1, :], 3.0)


def test_cross_section_without_times_in_window_fails(tmp_path: Path) -> None:
    _write_case(tmp_path)
    np.ones(KTOT * ITOT).tofile(tmp_path / "th.xz.000.00000.0000000")

    failed = binary_output.convert_cross_sections(
        tmp_path, "test.ini", variables="th", start_time=600, end_time=600
    )

    assert tmp_path / "th.xz.nc" in failed
    assert not (tmp_path / "th.xz.nc").exists()


def test_switch_written_as_true_is_on(tmp_path: Path) -> None:
    _write_case(tmp_path)
    ini = tmp_path / "test.ini"
    ini.write_text(ini.read_text().replace("swdump=1", "swdump=true"))
    _write_fields(tmp_path, ("u", "th"), (0, 60), seed=12)

    assert binary_output.convert_3d_fields(tmp_path, "test.ini") == []
    assert (tmp_path / "th.nc").exists()


def test_doubledump_appends_extra_dumps(tmp_path: Path) -> None:
    _write_case(tmp_path, endtime=60)
    ini = tmp_path / "test.ini"
    ini.write_text(ini.read_text().replace("swdump=1", "swdump=1\nswdoubledump=1"))

    def write_time(time: int, dt: int) -> None:
        # time.<otime> holds the iteration time and time step [ns].
        (tmp_path / f"time.{time:07d}").write_bytes(
            struct.pack("=QQi", time * 10**9, dt * 10**9, 0)
        )

    # The extra dump is one time step (here exactly 1 s) before the regular one.
    fields = _write_fields(tmp_path, ("th",), (0, 59, 60), seed=13)
    write_time(60, 1)
    binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", precision="double"
    )
    fields.update(_write_fields(tmp_path, ("th",), (119, 120), seed=14))
    write_time(120, 1)
    _restart_case(tmp_path, starttime=60, endtime=120)
    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", precision="double", append=True
    )

    assert failed == []
    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 59, 60, 119, 120])
        for t, time in enumerate((0, 59, 60, 119, 120)):
            np.testing.assert_allclose(
                ds["th"][t], fields["th", time].reshape(KTOT, JTOT, ITOT)
            )


def test_failed_conversion_leaves_no_file(tmp_path: Path) -> None:
    _write_case(tmp_path, endtime=60)
    _write_fields(tmp_path, ("th",), (0, 60), seed=20)
    np.zeros(5).tofile(tmp_path / "th.0000060")

    failed = binary_output.convert_3d_fields(tmp_path, "test.ini", variables="th")

    # A partial file would be skipped by the next run, which then succeeds.
    assert failed == [tmp_path / "th.nc"]
    assert not list(tmp_path.glob("*.nc"))
    assert not list(tmp_path.glob(".*"))

    _write_fields(tmp_path, ("th",), (60,), seed=21)
    assert binary_output.convert_3d_fields(tmp_path, "test.ini", variables="th") == []
    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 60])


def test_failed_overwrite_keeps_existing_files(tmp_path: Path) -> None:
    _write_case(tmp_path, endtime=60)
    _write_fields(tmp_path, ("th",), (0, 60), seed=22)
    for time in (0, 60):
        np.ones(JTOT * ITOT).tofile(tmp_path / f"ch4_path.xy.000.{time:07d}")
    binary_output.convert_3d_fields(tmp_path, "test.ini", variables="th")
    binary_output.convert_cross_sections(tmp_path, "test.ini", variables="ch4_path")

    # The binary output was archived in the meantime.
    for time in (0, 60):
        (tmp_path / f"th.{time:07d}").unlink()
        (tmp_path / f"ch4_path.xy.000.{time:07d}").unlink()
    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", overwrite=True
    )
    failed += binary_output.convert_cross_sections(
        tmp_path, "test.ini", variables="ch4_path", overwrite=True
    )

    assert tmp_path / "th.nc" in failed
    assert tmp_path / "ch4_path.xy.nc" in failed
    for name in ("th.nc", "ch4_path.xy.nc"):
        with xr.open_dataset(tmp_path / name, decode_times=False) as ds:
            np.testing.assert_allclose(ds["time"], [0, 60])


def test_missing_times_are_left_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_case(tmp_path, endtime=240)
    fields = _write_fields(tmp_path, ("th",), (0, 120), seed=23)
    for time in (0, 120):
        np.full(JTOT * ITOT, time, dtype=np.float64).tofile(
            tmp_path / f"ch4_path.xy.000.{time:07d}"
        )

    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", precision="double"
    )
    failed += binary_output.convert_cross_sections(
        tmp_path, "test.ini", variables="ch4_path"
    )

    assert failed == []
    assert "th.0000060" in caplog.text
    assert "ch4_path.xy.000.0000060" in caplog.text
    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 120])
        np.testing.assert_allclose(
            ds["th"][1], fields["th", 120].reshape(KTOT, JTOT, ITOT)
        )
    with xr.open_dataset(tmp_path / "ch4_path.xy.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 120])
        np.testing.assert_allclose(ds["ch4_path"][1], 120)


def test_no_time_after_end_time_is_converted(tmp_path: Path) -> None:
    _write_case(tmp_path, endtime=120)
    _write_fields(tmp_path, ("th",), (0, 60, 120), seed=24)
    for time in (0, 60, 120):
        np.ones(JTOT * ITOT).tofile(tmp_path / f"ch4_path.xy.000.{time:07d}")

    binary_output.convert_3d_fields(tmp_path, "test.ini", variables="th", end_time=90)
    binary_output.convert_cross_sections(
        tmp_path, "test.ini", variables="ch4_path", end_time=90
    )

    for name in ("th.nc", "ch4_path.xy.nc"):
        with xr.open_dataset(tmp_path / name, decode_times=False) as ds:
            np.testing.assert_allclose(ds["time"], [0, 60])


def _write_tracer(directory: Path, times: tuple[int, ...] = (0, 60)) -> np.ndarray:
    """Write dumps of ``th`` that span many orders of magnitude, and return them."""
    rng = np.random.default_rng(30)
    values = 10.0 ** rng.uniform(-12, 0, (len(times), KTOT, JTOT, ITOT))
    values[:, 0, 0, 0] = 1.0
    for time, field in zip(times, values):
        field.tofile(directory / f"th.{time:07d}")
    return values


def _read(path: Path, variable: str) -> np.ndarray:
    """Return all values of a NetCDF variable."""
    with xr.open_dataset(path, decode_times=False) as ds:
        return ds[variable].values


def _damage_stored_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the conversion write a value that differs from the binary file."""
    original = binary_output._write_files

    def write_files(
        ncfile: binary_output._NcFileWriter,
        files: list[binary_output._RawFile],
        times: list[float],
        cfg: binary_output._FieldConfig,
    ) -> None:
        original(ncfile, files, times, cfg)
        ncfile.var[0, 0, 0, 0] = 2.0

    monkeypatch.setattr(binary_output, "_write_files", write_files)


def test_significant_bits_keep_the_relative_precision(tmp_path: Path) -> None:
    _write_case(tmp_path)
    values = _write_tracer(tmp_path)

    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", significant_bits=10
    )

    assert failed == []
    stored = _read(tmp_path / "th.nc", "th")
    error = np.abs(stored / values - 1).max()
    assert 2.0**-14 < error <= 2.0**-11 * (1 + 1e-3)


def test_relative_threshold_sets_small_values_to_zero(tmp_path: Path) -> None:
    _write_case(tmp_path)
    values = _write_tracer(tmp_path)

    binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", relative_threshold=1e-6
    )

    stored = _read(tmp_path / "th.nc", "th")
    small = values < 1e-6
    assert small.any()
    assert not stored[small].any()
    np.testing.assert_array_equal(stored[~small], values[~small].astype(np.float32))
    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        assert ds["th"].attrs["zero_threshold"] == pytest.approx(1e-6)
        assert ds["th"].attrs["zero_threshold_fraction"] == 1e-6
        assert ds["th"].attrs["file_maximum"] == 1.0


def test_cross_sections_are_reduced_and_removed(tmp_path: Path) -> None:
    _write_case(tmp_path)
    rng = np.random.default_rng(31)
    values = 10.0 ** rng.uniform(-10, 0, (2, 2, KTOT, ITOT))
    for t, time in enumerate((0, 60)):
        for k, index in enumerate((0, 2)):
            values[t, k].tofile(tmp_path / f"th.xz.000.{index:05d}.{time:07d}")
    other = tmp_path / "u.xz.000.00000.0000000"
    other.touch()

    failed = binary_output.convert_cross_sections(
        tmp_path,
        "test.ini",
        variables="th",
        modes=["xz"],
        significant_bits=10,
        relative_threshold=1e-7,
        max_mass_loss=1e-3,
        remove_raw=True,
    )

    assert failed == []
    stored = _read(tmp_path / "th.xz.nc", "th").transpose(0, 2, 1, 3)
    kept = values >= 1e-7 * values.max()
    assert not stored[~kept].any()
    np.testing.assert_allclose(stored[kept], values[kept], rtol=2.0**-11 * 1.001)
    assert not list(tmp_path.glob("th.xz.0*"))
    assert other.exists()


def test_mass_loss_above_the_limit_keeps_the_raw_files(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_case(tmp_path)
    field = np.full(KTOT * JTOT * ITOT, 0.01)
    field[0] = 1.0
    for time in (0, 60):
        field.tofile(tmp_path / f"th.{time:07d}")
    options = {"variables": "th", "relative_threshold": 0.1, "remove_raw": True}

    with caplog.at_level(logging.ERROR):
        failed = binary_output.convert_3d_fields(
            tmp_path, "test.ini", max_mass_loss=1e-3, **options
        )

    assert failed == [tmp_path / "th.nc"]
    assert "more than the limit of 0.001" in caplog.text
    assert not list(tmp_path.glob("*.nc"))
    assert not list(tmp_path.glob(".*"))
    assert len(list(tmp_path.glob("th.0*"))) == 2

    # The sum changes by 19 %, which a higher limit accepts.
    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", max_mass_loss=0.5, **options
    )
    assert failed == []
    assert not list(tmp_path.glob("th.0*"))


def test_wrong_value_keeps_the_raw_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_case(tmp_path)
    _write_tracer(tmp_path)
    _damage_stored_values(monkeypatch)

    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", remove_raw=True
    )

    assert failed == [tmp_path / "th.nc"]
    assert not list(tmp_path.glob("*.nc"))
    assert len(list(tmp_path.glob("th.0*"))) == 2


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("threshold", [None, 1e-6])
def test_non_finite_values_keep_the_raw_files(
    tmp_path: Path, bad: float, threshold: Optional[float]
) -> None:
    _write_case(tmp_path)
    values = _write_tracer(tmp_path)
    values[1, 1, 1, 1] = bad
    values[1].tofile(tmp_path / "th.0000060")

    failed = binary_output.convert_3d_fields(
        tmp_path,
        "test.ini",
        variables="th",
        relative_threshold=threshold,
        remove_raw=True,
    )

    assert failed == [tmp_path / "th.nc"]
    assert len(list(tmp_path.glob("th.0*"))) == 2


def test_restart_fields_are_not_removed(tmp_path: Path) -> None:
    _write_case(tmp_path, endtime=120)
    _write_tracer(tmp_path, (0, 60, 120))
    (tmp_path / "time.0000060").touch()

    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", remove_raw=True
    )

    assert failed == []
    assert [p.name for p in tmp_path.glob("th.0*")] == ["th.0000060"]
    assert _read(tmp_path / "th.nc", "th").shape[0] == 3


def test_raw_files_stay_if_the_netcdf_file_exists(tmp_path: Path) -> None:
    _write_case(tmp_path)
    _write_tracer(tmp_path)
    binary_output.convert_3d_fields(tmp_path, "test.ini", variables="th")

    binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables="th", remove_raw=True
    )

    assert len(list(tmp_path.glob("th.0*"))) == 2


def test_decimals_are_verified(tmp_path: Path) -> None:
    _write_case(tmp_path)
    values = np.random.default_rng(32).normal(300.0, 3.0, (2, KTOT, JTOT, ITOT))
    for time, field in zip((0, 60), values):
        field.tofile(tmp_path / f"th.{time:07d}")

    failed = binary_output.convert_3d_fields(
        tmp_path,
        "test.ini",
        variables="th",
        least_significant_digit=2,
        remove_raw=True,
    )

    assert failed == []
    np.testing.assert_allclose(_read(tmp_path / "th.nc", "th"), values, atol=5e-3)


def test_subnormal_values_pass_the_verification(tmp_path: Path) -> None:
    _write_case(tmp_path)
    _write_grid(tmp_path, np.float32)
    values = np.linspace(1e-42, 2e-38, KTOT * JTOT * ITOT, dtype=np.float32)
    for time in (0, 60):
        values.tofile(tmp_path / f"th.{time:07d}")

    assert (
        binary_output.convert_3d_fields(
            tmp_path, "test.ini", variables="th", significant_bits=6
        )
        == []
    )


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"significant_bits": 10, "least_significant_digit": 3}, "cannot both"),
        ({"significant_bits": 24}, "between 1 and 23"),
        ({"significant_bits": 0}, "between 1 and 23"),
        ({"relative_threshold": 1.0}, "between 0 and 1"),
        ({"max_mass_loss": -0.1}, "negative"),
        ({"significant_bits": 10, "append": True}, "'append'"),
        ({"remove_raw": True, "append": True}, "'append'"),
        ({"remove_raw": True, "overwrite": True}, "'overwrite'"),
        ({"remove_raw": True, "kmax": 1}, "all 2 levels"),
    ],
)
def test_invalid_reduction_settings_raise(
    tmp_path: Path, options: dict, match: str
) -> None:
    _write_case(tmp_path)
    _write_tracer(tmp_path)

    with pytest.raises(ValueError, match=match):
        binary_output.convert_3d_fields(tmp_path, "test.ini", variables="th", **options)

    assert len(list(tmp_path.glob("th.0*"))) == 2


def _describe(variable: str, mode: Optional[str]) -> binary_output.OutputMetadata:
    """Describe a file as the metadata of a case would; picklable for the workers."""
    return binary_output.OutputMetadata(
        global_attrs={"case_id": "test.case", "output": mode or "3d", "ktot": KTOT},
        variable_attrs={"units": "K", "long_name": f"{variable} of the test"},
        coordinate_attrs={"z": {"long_name": "Full level height"}, "absent": {}},
        history="converter 1.0",
    )


@pytest.mark.parametrize("nprocs", [1, 2])
def test_convert_3d_fields_writes_metadata(tmp_path: Path, nprocs: int) -> None:
    _write_case(tmp_path)
    fields = _write_fields(tmp_path, ("u", "th"), (0, 60), seed=40)

    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", precision="double", nprocs=nprocs, describe=_describe
    )

    assert failed == []
    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        assert ds.attrs == {
            "case_id": "test.case",
            "output": "3d",
            "ktot": KTOT,
            "history": "converter 1.0; converted times 0 to 60 s",
        }
        assert ds["th"].attrs == {"units": "K", "long_name": "th of the test"}
        assert ds["z"].attrs == {"units": "m", "long_name": "Full level height"}
        assert ds["time"].attrs["units"] == "seconds since start"
        np.testing.assert_allclose(
            ds["th"][1], fields["th", 60].reshape(KTOT, JTOT, ITOT)
        )


def test_convert_cross_sections_writes_metadata(tmp_path: Path) -> None:
    _write_case(tmp_path)
    for time in (0, 60):
        np.full(JTOT * ITOT, float(time)).tofile(
            tmp_path / f"ch4_path.xy.000.{time:07d}"
        )

    binary_output.convert_cross_sections(
        tmp_path, "test.ini", variables=["ch4_path"], describe=_describe
    )

    with xr.open_dataset(tmp_path / "ch4_path.xy.nc", decode_times=False) as ds:
        assert ds.attrs["output"] == "xy"
        assert ds["ch4_path"].attrs["long_name"] == "ch4_path of the test"
        assert list(ds.data_vars) == ["ch4_path"]


def test_conversion_without_describe_writes_no_metadata(tmp_path: Path) -> None:
    _write_case(tmp_path)
    _write_fields(tmp_path, ("th",), (0, 60), seed=41)

    binary_output.convert_3d_fields(tmp_path, "test.ini", variables=["th"])

    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        assert ds.attrs == {}
        assert ds["th"].attrs == {}


def test_append_adds_a_history_line(tmp_path: Path) -> None:
    _write_case(tmp_path, endtime=60)
    fields = _write_fields(tmp_path, ("th",), (0, 60), seed=42)
    convert = {"variables": ["th"], "precision": "double", "describe": _describe}
    binary_output.convert_3d_fields(tmp_path, "test.ini", **convert)

    fields.update(_write_fields(tmp_path, ("th",), (120,), seed=43))
    _restart_case(tmp_path, starttime=60, endtime=120)
    for _ in range(2):
        # The second time, nothing is new and the file is left as it is.
        failed = binary_output.convert_3d_fields(
            tmp_path, "test.ini", append=True, **convert
        )
        assert failed == []

    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        assert ds.attrs["history"].splitlines() == [
            "converter 1.0; converted times 0 to 60 s",
            "converter 1.0; appended times 120 to 120 s",
        ]
        assert ds["th"].attrs["units"] == "K"
        for t, time in enumerate((0, 60, 120)):
            np.testing.assert_allclose(
                ds["th"][t], fields["th", time].reshape(KTOT, JTOT, ITOT)
            )


def test_metadata_is_verified_with_the_data(tmp_path: Path) -> None:
    """The lossy storage keeps its own attributes next to the metadata."""
    _write_case(tmp_path)
    _write_tracer(tmp_path)

    failed = binary_output.convert_3d_fields(
        tmp_path,
        "test.ini",
        variables=["th"],
        significant_bits=10,
        relative_threshold=1e-8,
        describe=_describe,
    )

    assert failed == []
    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        assert ds["th"].attrs["units"] == "K"
        assert ds["th"].attrs["zero_threshold_fraction"] == 1e-8
        assert ds.attrs["case_id"] == "test.case"


def test_failing_describe_is_reported(tmp_path: Path) -> None:
    _write_case(tmp_path)
    _write_fields(tmp_path, ("th",), (0, 60), seed=44)

    failed = binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables=["th"], describe=_failing_describe
    )

    assert failed == [tmp_path / "th.nc"]
    assert not (tmp_path / "th.nc").exists()


def _failing_describe(
    variable: str, mode: Optional[str]
) -> binary_output.OutputMetadata:
    raise RuntimeError(f"no metadata for {variable} ({mode})")
