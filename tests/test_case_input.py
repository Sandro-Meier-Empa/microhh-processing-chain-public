"""Tests for the generation of MicroHH surface and column input."""

import logging
from pathlib import Path

import ls2d
import microhhpy
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ls2d.column import spec

from microhh_processing_chain import case_input, spatial
from microhh_processing_chain import initialisation as init

ITOT = 6
JTOT = 5
THETA_SOIL = np.array([0.1, 0.2, 0.3, 0.4])
T_SOIL = np.array([281.1, 283.3, 285.7, 290.0])
SOIL_TYPE = 3


@pytest.fixture(autouse=True)
def _skip_land_use(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the vegetation input, which needs the global land-use dataset."""
    monkeypatch.setattr(
        microhhpy.land, "create_land_surface_input", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(case_input, "ensure_binary_precision", lambda *args: None)


def _make_icbc(
    directory: Path, float_type: case_input.FloatType, sst_at_lons: list[float]
) -> case_input.InitialBoundaryConditions:
    """Create inputs with synthetic ERA5 data, with SSTs given at 0 to 3 degE."""
    case = init.Case("test", "surface")
    case.directory = directory
    # Spans roughly 1 to 2 degE.
    domain = spatial.Domain(
        xsize=78000, ysize=50000, itot=ITOT, jtot=JTOT, lon=1.0, lat=46.0
    )
    icbc = case_input.InitialBoundaryConditions(
        case, domain, ls2d.grid.Grid_equidist(10, 100.0), float_type=float_type
    )
    icbc.lcc_path = directory / "lcc.tif"

    # Bypass the reader's constructor, which needs downloaded ERA5 files.
    era5 = object.__new__(ls2d.Read_era5)
    sst = np.tile(np.array(sst_at_lons), (1, 4, 1))
    era5.sst = np.ma.masked_array(sst, mask=np.zeros(sst.shape, dtype=bool))
    era5.lons = np.linspace(0.0, 3.0, 4)
    era5.lats = np.linspace(45.0, 48.0, 4)
    icbc._era5 = era5

    icbc.era5_les_input_mean = xr.Dataset(
        {
            "theta_soil": ("soil", THETA_SOIL),
            "t_soil": ("soil", T_SOIL),
            "type_soil": float(SOIL_TYPE),
        }
    )
    return icbc


@pytest.mark.parametrize("float_type", [np.float32, np.float64])
def test_surface_input_writes_soil_fields(
    tmp_path: Path, float_type: case_input.FloatType
) -> None:
    _make_icbc(tmp_path, float_type, [285.0] * 4).create_surface_input()

    # MicroHH orders the soil layers from the bottom up, ERA5 from the top down.
    expected = {
        "theta_soil": THETA_SOIL[::-1],
        "t_soil": T_SOIL[::-1],
        "index_soil": np.full(4, SOIL_TYPE - 1),
    }
    for name, profile in expected.items():
        path = tmp_path / f"{name}.0000000"
        assert path.stat().st_size == 4 * JTOT * ITOT * np.dtype(float_type).itemsize
        field = np.fromfile(path, dtype=float_type).reshape(4, JTOT, ITOT)
        np.testing.assert_array_equal(
            field, np.full(field.shape, profile[:, None, None], dtype=float_type)
        )


@pytest.mark.parametrize("float_type", [np.float32, np.float64])
def test_surface_input_writes_sst_with_lower_limit(
    tmp_path: Path, float_type: case_input.FloatType
) -> None:
    # SST rises eastward by 4 K per degree, and is below 280 K west of 1.25 degE.
    icbc = _make_icbc(tmp_path, float_type, [275.0, 279.0, 283.0, 287.0])
    icbc.create_surface_input()

    path = tmp_path / "t_bot_water.0000000"
    assert path.stat().st_size == JTOT * ITOT * np.dtype(float_type).itemsize
    field = np.fromfile(path, dtype=float_type).reshape(JTOT, ITOT)
    unlimited = 275.0 + 4.0 * icbc.domain.lon
    assert unlimited.min() < 280.0 < unlimited.max()
    np.testing.assert_allclose(field, np.maximum(unlimited, 280.0), rtol=1e-6)


def _make_les_input_icbc(
    directory: Path, n_av: int = 0
) -> case_input.InitialBoundaryConditions:
    """Create an instance on the default grid without any input data."""
    icbc = _make_icbc(directory, np.float32, [290.0] * 4)
    icbc.n_av = n_av
    return icbc


def _make_arco_dataset() -> xr.Dataset:
    """Create a generic 3D dataset like ls2d.read_era5_arco(), linear in height."""
    sizes = {
        "time": 2,
        "level": 137,
        "level_half": 138,
        "pressure_level": 3,
        "latitude": 5,
        "longitude": 5,
    }
    heights = {
        "level": np.linspace(10.0, 6e4, 137),
        "level_half": np.linspace(0.0, 6e4, 138),
    }
    ds = xr.Dataset(
        coords={
            "time": pd.date_range("2021-08-12", periods=2, freq="h"),
            "pressure_level": [1e5, 5e4, 1e4],
            "latitude": 45.5 + 0.25 * np.arange(5),
            "longitude": 1.0 + 0.25 * np.arange(5),
        },
        attrs={"central_lat": 46.0, "central_lon": 1.5},
    )
    for name, (dims, _, _) in spec.required.items():
        values = np.ones([sizes[dim] for dim in dims])
        if len(dims) > 1 and dims[1] in heights:
            height = heights[dims[1]][:, None, None]
            if name in ("z", "zh"):
                values = values * height
            elif name in ("p", "ph"):
                values = values * (1e5 - 1.5 * height)
        ds[name] = (dims, values)
    # Horizontal mean 1 over 3 x 3 points, but 0 in the centre column.
    u = np.full(ds["u"].shape, 1.125)
    u[:, :, 2, 2] = 0.0
    ds["u"] = (ds["u"].dims, u)
    sst = np.full((2, 5, 5), 290.0)
    sst[:, :, 0] = np.nan
    ds["sst"] = (("time", "latitude", "longitude"), sst)
    return ds


@pytest.mark.parametrize(("n_av", "expected"), [(0, 0.0), (1, 1.0)])
def test_era5_from_arco_dataset(tmp_path: Path, n_av: int, expected: float) -> None:
    icbc = _make_les_input_icbc(tmp_path, n_av)

    icbc.era5 = _make_arco_dataset()

    assert icbc.era5_les_input.sizes["z"] == icbc.vgrid.kmax
    np.testing.assert_allclose(icbc.era5_les_input["u"], expected, atol=1e-12)
    sst, lons, lats = icbc._get_era5_sst()
    assert sst.shape == (lats.size, lons.size)
    mask = np.ma.getmaskarray(sst)
    assert mask[:, 0].all() and not mask[:, 1:].any()


def test_era5_from_column_dataset(tmp_path: Path) -> None:
    icbc = _make_les_input_icbc(tmp_path)
    icbc.era5 = _make_arco_dataset()
    column = icbc.era5_les_input

    icbc.era5 = column

    xr.testing.assert_identical(icbc.era5_les_input, column)
    with pytest.raises(ValueError, match="Spatial ERA5 SSTs"):
        icbc._get_era5_sst()
    with pytest.raises(ValueError, match="different vertical grid"):
        icbc.era5 = column.isel(z=slice(0, 5))
    with pytest.raises(TypeError, match="neither"):
        icbc.era5 = xr.Dataset({"u": ("time", [1.0])})


@pytest.mark.parametrize("n_av", [0, 1])
def test_n_av_with_read_era5_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    n_av: int,
) -> None:
    icbc = _make_les_input_icbc(tmp_path, n_av)
    era5 = object.__new__(ls2d.Read_era5)
    with pytest.raises(ValueError, match="calculate_forcings"):
        icbc._get_les_input(era5)

    monkeypatch.setattr(era5, "z_mean", np.zeros(1), raising=False)
    monkeypatch.setattr(ls2d.Read_era5, "get_les_input", lambda self, z: xr.Dataset())
    with caplog.at_level(logging.WARNING, logger=case_input.logger.name):
        icbc._get_les_input(era5)

    assert ("has no effect" in caplog.text) is (n_av > 0)


def test_cams_reader_is_reusable_and_ozone_is_renamed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def get_les_input(self: ls2d.Read_cams, z: np.ndarray, n_av: int) -> xr.Dataset:
        # The reader replaces its data with the averaging area.
        calls.append((self.ds_ml, n_av))
        self.ds_ml = xr.Dataset()
        return xr.Dataset({"go3": ("z", z), "go3_lay": ("lay", [1.0])})

    monkeypatch.setattr(ls2d.Read_cams, "get_les_input", get_les_input)
    cams = object.__new__(ls2d.Read_cams)
    data = xr.Dataset({"go3": ("level", [1.0])})
    cams.ds_ml = data
    icbc = _make_les_input_icbc(tmp_path, n_av=1)

    icbc.cams_eac4 = cams
    icbc.cams_eac4 = cams

    assert [n_av for _, n_av in calls] == [1, 1]
    assert all(ds is data for ds, _ in calls)
    assert set(icbc.cams_eac4_les_input.data_vars) == {"o3", "o3_lay"}


def test_dedicated_co2_tracers_get_zero_profiles(tmp_path: Path) -> None:
    icbc = _make_les_input_icbc(tmp_path)
    icbc.era5 = _make_arco_dataset()
    icbc._species_cams = {"co2": np.full((2, 10), 4e-4)}
    assert "co2_plant_nudge" not in icbc.get_timedep_ls()

    icbc.dedicated_co2_tracers = ["co2_plant"]
    timedep = icbc.get_timedep_ls()

    for tracer in ("co2_t", "co2_plant"):
        for kind in ("nudge", "inflow"):
            np.testing.assert_array_equal(timedep[f"{tracer}_{kind}"], 0.0)
    np.testing.assert_array_equal(timedep["co2_bg_inflow"], 4e-4)
