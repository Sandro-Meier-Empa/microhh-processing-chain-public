"""Tests for the source-strength profiles."""

from typing import cast

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from conftest import (
    LIBRARY_SOURCE_Y0,
    LIBRARY_SOURCE_Z0,
    LIBRARY_TRACERS,
    LibraryCaseFactory,
)

import microhh_processing_chain.initialisation as init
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


@pytest.mark.parametrize("spelling", ["False", "false", "0"])
def test_get_source_strength_string_booleans(
    make_library_case: LibraryCaseFactory, spelling: str
) -> None:
    """A library .ini spells the mass-source switch as text for every source."""
    case = make_library_case(swvmr=(spelling,) * len(LIBRARY_TRACERS))
    strengths = sources.get_source_strength(case, to_unit="kg/s")
    assert strengths.tolist() == [1.0] * len(LIBRARY_TRACERS)


@pytest.mark.parametrize(
    ("tracer", "gas"),
    [("ch4", "CH4"), ("ch4_valve_1m", "CH4"), ("CO2_stack", "CO2"), ("dye", None)],
)
def test_tracer_gas(tracer: str, gas: str) -> None:
    assert sources.tracer_gas(tracer) == gas


def test_has_sources(make_library_case: LibraryCaseFactory) -> None:
    case = make_library_case()
    assert sources.has_sources(case)
    assert sources.sources_file_path(case) == case.directory / "lib_sources.nc"
    case.config.set_value("source", "swsource", 0)
    assert not sources.has_sources(case)
    case.config.remove_value("source")
    assert not sources.has_sources(case)


def test_source_table_of_constant_sources(
    make_library_case: LibraryCaseFactory,
) -> None:
    table = sources.source_table(make_library_case())

    assert table.sizes == {"source": len(LIBRARY_TRACERS)}
    assert table["source"].values.tolist() == list(range(len(LIBRARY_TRACERS)))
    assert table["tracer"].values.tolist() == list(LIBRARY_TRACERS)
    np.testing.assert_array_equal(table["source_y0"], LIBRARY_SOURCE_Y0)
    np.testing.assert_array_equal(table["source_z0"], LIBRARY_SOURCE_Z0)
    np.testing.assert_array_equal(table["sigma_z"], 0.25)
    np.testing.assert_array_equal(table["line_x"], 0.0)
    np.testing.assert_array_equal(table["swvmr"], 0)
    np.testing.assert_array_equal(table["emission_rate"], 1.0)
    assert table["emission_rate"].attrs["units"] == "kg s-1"
    assert table["source_x0"].attrs["units"] == "m"


def test_source_table_describes_line_and_vmr_sources(
    make_library_case: LibraryCaseFactory,
) -> None:
    """Sources that a single emission point cannot describe are not refused."""
    count = len(LIBRARY_TRACERS)
    swvmr = ["False"] * count
    swvmr[2] = "True"
    line_x = ["0"] * count
    line_x[1] = "8.0"
    case = make_library_case(swvmr=swvmr, source=(f"line_x={','.join(line_x)}",))

    table = sources.source_table(case)

    assert table["line_x"].values.tolist() == [0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert table["swvmr"].values.tolist() == [0, 0, 1, 0, 0, 0, 0]
    # 1 kmol s-1 of CH4 is 16.0425 kg s-1.
    assert table["emission_rate"].values[2] == pytest.approx(16.0425, rel=1e-3)
    assert table["emission_rate"].values[1] == 1.0


def _write_timedep(case: init.Case, variables: dict[str, list[float]]) -> None:
    times = np.array([0.0, 300.0, 600.0])
    timedep = xr.Dataset(
        {name: ("time_source", values) for name, values in variables.items()},
        coords={"time_source": ("time_source", times)},
    )
    xr.DataTree.from_dict({"/": xr.Dataset(), "/timedep": timedep}).to_netcdf(
        case.initial_conditions_file_path
    )


def test_source_table_of_time_dependent_sources(
    make_library_case: LibraryCaseFactory,
) -> None:
    count = len(LIBRARY_TRACERS)
    case = make_library_case(source=("swtimedep_strength=1", "swtimedep_location=true"))
    variables = {}
    for index in range(count):
        variables[f"source_strength_{index}"] = [0.0, float(index), 2.0 * index]
        variables[f"source_x0_{index}"] = [4.0, 5.0, 6.0]
        variables[f"source_y0_{index}"] = [LIBRARY_SOURCE_Y0[index]] * 3
        variables[f"source_z0_{index}"] = [LIBRARY_SOURCE_Z0[index]] * 3
    _write_timedep(case, variables)

    table = sources.source_table(case)

    assert table["time_source"].values.tolist() == [0.0, 300.0, 600.0]
    assert table["time_source"].attrs["units"] == "s"
    assert table["emission_rate"].dims == ("source", "time_source")
    assert table["emission_rate"].values[3].tolist() == [0.0, 3.0, 6.0]
    assert table["source_x0"].dims == ("source", "time_source")
    assert table["source_x0"].values[0].tolist() == [4.0, 5.0, 6.0]
    # The settings that MicroHH holds constant keep one value per source.
    assert table["sigma_x"].dims == ("source",)


def test_source_table_needs_the_time_dependent_input(
    make_library_case: LibraryCaseFactory,
) -> None:
    case = make_library_case(source=("swtimedep_strength=1",))
    with pytest.raises(ValueError, match="/timedep"):
        sources.source_table(case)

    _write_timedep(case, {"source_strength_0": [0.0, 1.0, 2.0]})
    with pytest.raises(ValueError, match="source_strength_1"):
        sources.source_table(case)


def test_emission_rate_of_the_table_agrees_with_get_source_strength(
    make_library_case: LibraryCaseFactory,
) -> None:
    """Sources of the ``[source]`` group, spelled ``swsource=1`` as in old runs."""
    case = make_library_case()
    assert case.config["source"]["swsource"] == 1

    table = sources.source_table(case)

    np.testing.assert_array_equal(
        table["emission_rate"], sources.get_source_strength(case, to_unit="kg/s")
    )
    assert "cells_x" not in table


def test_source_table_of_a_time_dependent_strength_only(
    make_library_case: LibraryCaseFactory,
) -> None:
    count = len(LIBRARY_TRACERS)
    case = make_library_case(source=("swtimedep_strength=1",))
    _write_timedep(
        case,
        {f"source_strength_{i}": [0.0, 1.0 + i, 0.5] for i in range(count)},
    )

    table = sources.source_table(case)

    assert table["emission_rate"].dims == ("source", "time_source")
    assert table["emission_rate"].sel(source=2).values.tolist() == [0.0, 3.0, 0.5]
    # get_source_strength gives the largest rate over time.
    np.testing.assert_allclose(
        table["emission_rate"].max("time_source"),
        sources.get_source_strength(case, to_unit="kg/s"),
    )
    # The position does not change, so it has one value per source.
    assert table["source_x0"].dims == ("source",)
