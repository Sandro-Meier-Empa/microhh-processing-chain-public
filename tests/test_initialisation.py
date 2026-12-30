"""Tests for the MicroHH case class."""

from pathlib import Path

import pytest
from conftest import LIBRARY_TRACERS, LibraryCaseFactory

import microhh_processing_chain.initialisation as init


def test_grid_spacing(tmp_path: Path) -> None:
    """The spacing is returned as floats in the order x, y."""
    directory = tmp_path / "test.case"
    directory.mkdir()
    (directory / "test.ini").write_text(
        "[grid]\nitot=8\njtot=4\nktot=2\nxsize=100\nysize=80\nzsize=40\n"
    )

    spacing = init.read_case(directory).grid_spacing()

    assert spacing == (12.5, 20.0)
    assert all(isinstance(step, float) for step in spacing)


def test_config_bool_reads_text_switches(
    make_library_case: LibraryCaseFactory,
) -> None:
    case = make_library_case(swvmr=("true", "False", "1", "0", "on", "no", 0))
    assert case.config_bool_list("source", "swvmr") == [
        True,
        False,
        True,
        False,
        True,
        False,
        False,
    ]
    assert case.config_bool_list("source", "swtimedep_strength") == [False]
    assert case.config_bool_list("source", "absent", default=True) == [True]
    assert case.config_bool("source", "swtimedep_strength", True) is False
    assert case.config_bool("source", "absent", True) is True
    with pytest.raises(ValueError, match="config_bool_list"):
        case.config_bool("source", "swvmr", False)
    with pytest.raises(ValueError, match="no '\\[source\\] absent'"):
        case.config_bool_list("source", "absent")


def test_config_bool_rejects_values_that_are_no_switch(
    make_library_case: LibraryCaseFactory,
) -> None:
    case = make_library_case(swvmr=("maybe",) * len(LIBRARY_TRACERS))
    with pytest.raises(ValueError, match="as a boolean"):
        case.config_bool_list("source", "swvmr")
