"""Tests for the MicroHH case class."""

from pathlib import Path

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
