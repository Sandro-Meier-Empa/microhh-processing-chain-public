"""Tests for the wind-profile helpers."""

import ddeq
import numpy as np
import pytest
import xarray as xr
from scipy.optimize import brentq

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


def test_virtual_heat_flux_is_kinematic() -> None:
    # 100 W m-2 is 0.081 K m s-1; a moisture flux adds 0.61 T E / rho.
    assert wind.calculate_virtual_turbulent_heat_flux(100.0, 0.0, t=290.0) == (
        pytest.approx(100.0 / (1.225 * 1003.5))
    )
    assert wind.calculate_virtual_turbulent_heat_flux(0.0, 1e-4, t=290.0) == (
        pytest.approx(0.61 * 290.0 * 1e-4 / 1.225)
    )


@pytest.mark.parametrize(
    ("wind_speed", "z0", "heat_flux"),
    [(5.0, 0.01, 100.0), (1.0, 0.05, 250.0), (5.0, 0.01, -20.0)],
)
def test_calculate_u_star_with_heat_flux_matches_similarity_theory(
    wind_speed: float, z0: float, heat_flux: float
) -> None:
    # Regression: the heat flux was divided by the temperature, which made the
    # Obukhov length 290 times too long and removed the stability correction.
    z, t, kappa = 10.0, 290.0, 0.4

    def residual(u_star: float) -> float:
        """Wind at z minus the target, with the equations written out."""
        l_mo = -(u_star**3) * t / (kappa * 9.81 * heat_flux / (1.225 * 1003.5))
        if l_mo < 0:
            phi_m = (1 + 3.6 * abs(z / l_mo) ** (2 / 3)) ** -0.5
            psi_m = 3 * np.log((1 + 1 / phi_m) / 2)
        else:
            psi_m = -4.8 * z / l_mo
        return u_star / kappa * (np.log(z / z0) - psi_m) - wind_speed

    neutral = kappa * wind_speed / np.log(z / z0)
    expected = brentq(residual, 0.8 * neutral, 3.0 * neutral)

    u_star = wind.calculate_u_star(wind_speed, z, z0, t=t, e=0.0, h=heat_flux)

    assert u_star == pytest.approx(expected, rel=1e-6)
    # The correction matters: without it u* is the neutral value.
    assert abs(u_star - neutral) > 0.05 * neutral


def test_calculate_u_star_without_solution_raises() -> None:
    # 1 m s-1 under -30 W m-2: the stable correction exceeds the wind.
    with pytest.raises(ValueError, match="No friction velocity"):
        wind.calculate_u_star(1.0, 10.0, 0.01, t=290.0, e=0.0, h=-30.0)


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
