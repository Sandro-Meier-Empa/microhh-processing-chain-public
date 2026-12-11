"""Tests for the wind-profile helpers."""

import numpy as np
import pytest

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
