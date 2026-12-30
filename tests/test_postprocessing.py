"""Tests for archiving MicroHH case files to store and zipping binary output."""

import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from conftest import LibraryCaseFactory

import microhh_processing_chain.initialisation as init
from microhh_processing_chain import postprocessing as post


def _make_post_processing(tmp_path: Path) -> post.PostProcessing:
    """Create a case directory with an INI file, a log and an output folder."""
    case_directory = tmp_path / "scratch" / "test.archive"
    case_directory.mkdir(parents=True)

    lines = ["[master]", "npx=1", "npy=1", "", "[time]", "starttime=0", ""]
    (case_directory / "test.ini").write_text("\n".join(lines))
    (case_directory / "run_microhh_1.out").write_text("run log\n")

    output = case_directory / "output"
    (output / "nested").mkdir(parents=True)
    (output / "a.txt").write_text("a\n")
    (output / "nested" / "b.txt").write_text("b\n")

    return post.PostProcessing(init.read_case(case_directory))


def test_copies_file_and_folder_to_store(tmp_path: Path) -> None:
    pp = _make_post_processing(tmp_path)
    store = tmp_path / "store"
    store.mkdir()

    pp.move_pattern_to_store("test.ini", store_path=store)
    pp.move_pattern_to_store("output", store_path=store)

    assert (store / "test.ini").read_text() == (
        pp.case.directory / "test.ini"
    ).read_text()
    assert (store / "output" / "nested" / "b.txt").read_text() == "b\n"


def test_identical_existing_copy_is_skipped(tmp_path: Path) -> None:
    pp = _make_post_processing(tmp_path)
    store = tmp_path / "store"
    store.mkdir()
    pp.move_pattern_to_store("output", store_path=store)

    pp.move_pattern_to_store("output", store_path=store)

    assert (store / "output" / "a.txt").read_text() == "a\n"


def test_differing_existing_file_raises(tmp_path: Path) -> None:
    pp = _make_post_processing(tmp_path)
    store = tmp_path / "store"
    store.mkdir()
    (store / "test.ini").write_text("stale\n")

    with pytest.raises(FileExistsError, match=re.escape("test.ini")):
        pp.move_pattern_to_store("test.ini", store_path=store)

    assert (store / "test.ini").read_text() == "stale\n"


def test_differing_existing_folder_names_the_mismatched_files(tmp_path: Path) -> None:
    pp = _make_post_processing(tmp_path)
    store = tmp_path / "store"
    store.mkdir()
    shutil.copytree(pp.case.directory / "output", store / "output")
    (store / "output" / "a.txt").write_text("changed\n")
    (store / "output" / "nested" / "b.txt").unlink()

    with pytest.raises(FileExistsError) as error:
        pp.move_pattern_to_store("output", store_path=store)

    message = str(error.value)
    assert "a.txt" in message
    assert str(Path("nested", "b.txt")) in message


def test_overwrite_replaces_differing_copy(tmp_path: Path) -> None:
    pp = _make_post_processing(tmp_path)
    store = tmp_path / "store"
    store.mkdir()
    (store / "test.ini").write_text("stale\n")

    pp.move_pattern_to_store("test.ini", store_path=store, overwrite=True)

    assert (store / "test.ini").read_text() == (
        pp.case.directory / "test.ini"
    ).read_text()


def test_corrupt_copy_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pp = _make_post_processing(tmp_path)
    store = tmp_path / "store"
    store.mkdir()

    def truncating_copy(src: Path, dst: Path) -> None:
        Path(dst).write_bytes(Path(src).read_bytes()[:-1])

    monkeypatch.setattr(post.shutil, "copy", truncating_copy)

    with pytest.raises(OSError, match="does not match"):
        pp.move_pattern_to_store("test.ini", store_path=store)


def test_archive_case_on_store_copies_and_verifies(tmp_path: Path) -> None:
    pp = _make_post_processing(tmp_path)
    store = tmp_path / "store"

    pp.archive_case_on_store(store)
    pp.archive_case_on_store(store)

    archived = store / pp.case.full_name
    assert sorted(p.name for p in archived.iterdir()) == [
        "run_microhh_1.out",
        "test.ini",
    ]
    assert (archived / "run_microhh_1.out").read_text() == "run log\n"


def _write_binary_files(pp: post.PostProcessing) -> dict[str, bytes]:
    """Write a few binary output files and return their content by name."""
    content = {
        "ch4_path.xy.000.0000000": b"\x00" * 24,
        "ch4_path.xy.000.0000060": b"\x01" * 24,
        "u.0000060": b"\x02" * 48,
    }
    for name, data in content.items():
        (pp.case.directory / name).write_bytes(data)
    return content


@pytest.mark.parametrize(
    ("pattern", "archive", "zipped"),
    [
        ({}, "binary_files.zip", 3),
        ({"file_pattern": "ch4_path.xy.000"}, "ch4_path.xy.000.zip", 2),
    ],
)
def test_zipped_binary_files_are_restored(
    tmp_path: Path, pattern: dict[str, str], archive: str, zipped: int
) -> None:
    # Regression: unzip looked for 'binary_grid_files.zip', which zip never wrote.
    pp = _make_post_processing(tmp_path)
    content = _write_binary_files(pp)
    directory = pp.case.directory

    pp.zip_binary_files(remove_files=True, **pattern)

    assert (directory / archive).is_file()
    assert sum((directory / name).exists() for name in content) == 3 - zipped
    assert not list(directory.glob("*.part"))

    pp.unzip_binary_files(remove_zip_file=True, **pattern)

    assert not (directory / archive).exists()
    assert {name: (directory / name).read_bytes() for name in content} == content


def test_corrupt_zip_keeps_binary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: the files were removed without a look at the archive.
    pp = _make_post_processing(tmp_path)
    content = _write_binary_files(pp)
    directory = pp.case.directory
    monkeypatch.setattr(zipfile.ZipFile, "testzip", lambda self: "u.0000060")

    with pytest.raises(OSError, match="does not hold its files unchanged"):
        pp.zip_binary_files(remove_files=True)

    assert {name: (directory / name).read_bytes() for name in content} == content
    assert not list(directory.glob("*.zip*"))


def test_unzip_keeps_archive_by_default(tmp_path: Path) -> None:
    pp = _make_post_processing(tmp_path)
    _write_binary_files(pp)

    pp.zip_binary_files()
    pp.unzip_binary_files()

    assert (pp.case.directory / "binary_files.zip").is_file()


def test_files_without_attributes_get_units_when_opened(
    make_library_case: LibraryCaseFactory,
) -> None:
    """Files converted before the metadata existed are described on opening."""
    case = make_library_case()
    for variable in ("ch4_valve_1m", "u", "p"):
        dims = ("time", "z", "y", "xh" if variable == "u" else "x")
        xr.Dataset(
            {variable: (dims, np.zeros((1, 2, 2, 2), dtype="float32"))}
        ).to_netcdf(case.directory / f"{variable}.nc")
    pp = post.PostProcessing(case)

    tracer = pp.open_3d_prognostic_variable("ch4_valve_1m")["ch4_valve_1m"]
    assert tracer.attrs["units"] == "kg kg-1"
    assert tracer.attrs["long_name"] == "ch4_valve_1m mass mixing ratio"
    assert pp.open_3d_prognostic_variable("u")["u"].attrs["units"] == "m s-1"
    # MicroHH stores the pressure divided by the density.
    assert pp.open_3d_prognostic_variable("p")["p"].attrs["units"] == "m2 s-2"
