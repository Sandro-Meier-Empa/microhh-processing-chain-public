"""Tests for reading, editing and writing MicroHH namelists."""

from pathlib import Path

import pytest

from microhh_processing_chain.namelist import Namelist


def test_namelist_ducktypes_values(tmp_path: Path) -> None:
    ini_file = tmp_path / "case.ini"
    ini_file.write_text(
        "# comment\n[grid]\nitot=64\nxsize=3.2e3\n\n"
        "[source]\nsourcelist=ch4,co2\nstrength=0.5, 1\nname=inf\n"
    )

    nl = Namelist(ini_file)

    assert nl["grid"]["itot"] == 64
    assert isinstance(nl["grid"]["itot"], int)
    assert nl["grid"]["xsize"] == pytest.approx(3200.0)
    assert nl["source"]["sourcelist"] == ["ch4", "co2"]
    assert nl["source"]["strength"] == [0.5, 1]
    assert nl["source"]["name"] == "inf"

    raw = Namelist(ini_file, ducktype=False)
    assert raw["grid"]["itot"] == "64"


def test_namelist_access_styles(tmp_path: Path) -> None:
    ini_file = tmp_path / "case.ini"
    ini_file.write_text("[grid]\nitot=64\n")
    nl = Namelist(ini_file)

    assert nl.grid.itot == 64
    assert nl.get("grid", "itot") == 64
    assert nl.get("grid", "jtot", default=1) == 1
    assert nl.get("time", "endtime", default=0) == 0
    assert nl.get("grid") == {"itot": 64}
    with pytest.raises(KeyError, match="time"):
        nl["time"]
    with pytest.raises(AttributeError, match="time"):
        _ = nl.time


def test_namelist_save_round_trip(tmp_path: Path) -> None:
    ini_file = tmp_path / "case.ini"
    ini_file.write_text("[grid]\nitot=64\njtot=32\n\n[buffer]\nzstart=100\n")
    nl = Namelist(ini_file)

    nl.set_value("time", "endtime", 3600)
    nl.set_value("source", "swsource", True)
    nl.set_value("source", "sourcelist", ["ch4", "co2"])
    nl.remove_value("grid", "jtot")
    nl.remove_value("buffer")

    with pytest.raises(FileExistsError):
        nl.save(ini_file)
    nl.save(ini_file, allow_overwrite=True)

    read_back = Namelist(ini_file)
    assert read_back.groups == {
        "grid": {"itot": 64},
        "time": {"endtime": 3600},
        "source": {"swsource": 1, "sourcelist": ["ch4", "co2"]},
    }
