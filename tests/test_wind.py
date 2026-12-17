"""Tests for the wind-profile helpers."""

import ddeq
import numpy as np
import pytest
import xarray as xr

from microhh_processing_chain import wind


def test_calculate_u_star_neutral_matches_log_profile() -> None:
    wind_speed = 2.2
    z = 100.0
    z0 = 0.1

    u_star = wind.calculate_u_star(wind_speed, z, z0, t=290.0, e=0.0, h_turb=1e-9)

    assert np.isscalar(u_star)
    assert u_star == pytest.approx(0.4 * wind_speed / np.log(z / z0), rel=1e-6)


def test_calculate_u_star_with_zero_sensible_heat_flux() -> None:
    u_star = wind.calculate_u_star(2.2, 640.0, 0.1, t=290.0, e=0.0, h=0.0)

    assert u_star == pytest.approx(0.4 * 2.2 / np.log(640.0 / 0.1), rel=1e-6)


def test_monin_obukhov_length_is_infinite_without_heat_flux() -> None:
    assert wind.calculate_monin_obukhov_length(0.3, 290.0, 0.0) == np.inf


def test_add_speed_and_direction_derives_missing_variables() -> None:
    wind_data = xr.Dataset(
        {
            "u": ("x", np.array([3.0, 0.0, -1.5], dtype="float32")),
            "v": ("x", np.array([4.0, -2.0, 1.5], dtype="float32")),
        }
    )

    result = wind.WindProcessing._add_speed_and_direction(wind_data)

    np.testing.assert_allclose(result["speed"], np.hypot(wind_data.u, wind_data.v))
    np.testing.assert_allclose(
        result["direction"],
        ddeq.wind.calculate_wind_direction(wind_data.u, wind_data.v),
    )
    assert result["speed"].attrs["units"] == "m s-1"
    assert result["direction"].attrs["units"] == "°"


def test_add_speed_and_direction_keeps_stored_variables() -> None:
    wind_data = xr.Dataset(
        {
            "u": ("x", [3.0, 0.0]),
            "v": ("x", [4.0, -2.0]),
            "speed": ("x", [-1.0, -2.0]),
            "direction": ("x", [-3.0, -4.0]),
        }
    )

    result = wind.WindProcessing._add_speed_and_direction(wind_data)

    np.testing.assert_array_equal(result["speed"], [-1.0, -2.0])
    np.testing.assert_array_equal(result["direction"], [-3.0, -4.0])
