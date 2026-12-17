"""Tests for reading MicroHH binary output and converting it to NetCDF."""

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
                "sampletime=60",
                "dumplist=u,th",
                "",
                "[cross]",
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


def test_convert_3d_fields_perslice_and_kmax(tmp_path: Path) -> None:
    _write_case(tmp_path)
    values = np.arange(KTOT * JTOT * ITOT, dtype=np.float64)
    for time in (0, 60):
        values.tofile(tmp_path / f"th.{time:07d}")

    binary_output.convert_3d_fields(
        tmp_path, "test.ini", variables=["th"], perslice=True, kmax=1
    )

    with xr.open_dataset(tmp_path / "th.nc", decode_times=False) as ds:
        assert ds.sizes["z"] == 1
        np.testing.assert_allclose(
            ds["th"][0, 0], values[: JTOT * ITOT].reshape(JTOT, ITOT)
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
