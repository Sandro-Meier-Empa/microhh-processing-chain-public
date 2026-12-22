"""Tests for the source-strength profiles."""

from typing import cast

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from microhh_processing_chain import sources


def _active_hours(start: str, end: str, day: str, timezone: str = "UTC") -> list[str]:
    """Return the UTC hours of a day at which an interval emits."""
    reference = cast(pd.Timestamp, pd.Timestamp(day))
    reference_end = cast(pd.Timestamp, pd.Timestamp(f"{day} 23:00"))
    profile = sources.create_strength_profiles(
        [start],
        [end],
        [2.0],
        reference_start=reference,
        reference_end=reference_end,
        from_unit="kg/s",
        to_unit="kg/s",
        gas_mass="CH4",
        spacing="1h",
        timezone=timezone,
    )
    strength = profile["strength"].isel(source=0)
    assert set(np.unique(strength)) <= {0.0, 2.0}
    assert pd.Timestamp(profile["time"].values[0]) == reference
    active = pd.DatetimeIndex(profile["time"].values[strength > 0])
    return active.strftime("%H").tolist()


@pytest.mark.parametrize(
    ("day", "timezone", "expected"),
    [
        ("2021-08-12", "UTC", ["08", "09", "10"]),
        # Daylight saving time in summer only.
        ("2021-08-12", "Europe/Berlin", ["06", "07", "08"]),
        ("2021-01-12", "Europe/Berlin", ["07", "08", "09"]),
        # A fixed offset, e.g. for schedules in local standard time.
        ("2021-08-12", "+01:00", ["07", "08", "09"]),
    ],
)
def test_strength_profile_in_local_time(
    day: str, timezone: str, expected: list[str]
) -> None:
    assert _active_hours("08:00:00", "10:00:00", day, timezone=timezone) == expected


def test_strength_profile_defaults_to_utc() -> None:
    assert _active_hours("08:00:00", "10:00:00", "2021-08-12") == ["08", "09", "10"]


def test_local_schedule_may_cross_midnight_in_utc() -> None:
    # 18 to 22 h in New York is 22 to 02 h UTC in summer.
    hours = _active_hours(
        "18:00:00", "22:00:00", "2021-08-12", timezone="America/New_York"
    )
    assert hours == ["00", "01", "02", "22", "23"]


def test_time_zone_needs_references_with_a_date() -> None:
    def create(timezone: str) -> xr.Dataset:
        return sources.create_strength_profiles(
            ["00:05:00"],
            ["00:10:00"],
            [1.0],
            reference_start="00:00:00",
            reference_end="01:00:00",
            from_unit="kg/s",
            to_unit="kg/s",
            gas_mass="CH4",
            timezone=timezone,
        )

    assert create("UTC")["strength"].max() == 1.0
    with pytest.raises(ValueError, match="with a date"):
        create("Europe/Berlin")
