"""Tests for the generation of MicroHH surface input."""

from pathlib import Path

import ls2d
import microhhpy
import numpy as np
import pytest
import xarray as xr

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
