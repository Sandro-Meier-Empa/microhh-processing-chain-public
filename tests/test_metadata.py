"""Tests for the metadata of converted MicroHH output."""

import logging
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import xarray as xr
from conftest import LIBRARY_DX, LIBRARY_TRACERS, LibraryCaseFactory

import microhh_processing_chain
import microhh_processing_chain.initialisation as init
from microhh_processing_chain import metadata

LOG = """Starting run on 1 processes
Microhh git-hash: {version}
Precision: Single (32-bits floats)
Simulation name: lib
Simulation mode: {mode}
[grid][xsize]                 =          24
"""


def _write_log(case: init.Case, name: str, version: str, mode: str = "run") -> None:
    (case.directory / name).write_text(LOG.format(version=version, mode=mode))


def test_model_run_is_read_from_the_logs_of_every_leg(
    make_library_case: LibraryCaseFactory,
) -> None:
    case = make_library_case()
    _write_log(case, "init_microhh_100.out", "2.0.0-1-gaaaaaaa", mode="init")
    _write_log(case, "run_microhh_101.out", "2.0.2-611-gc5cbdea5-dirty")
    _write_log(case, "run_microhh_205.out", "2.0.2-612-gd00dfeed")
    # The log of the time steps names no version.
    (case.directory / "lib.out").write_text("ITER TIME CPUDT\n0 0 0.1\n")

    run = metadata.read_model_run(case)

    assert run.versions == ("2.0.2-611-gc5cbdea5-dirty", "2.0.2-612-gd00dfeed")
    assert run.precisions == ("single",)
    assert run.logs == ("run_microhh_101.out", "run_microhh_205.out")
    assert run.job_ids == ("101", "205")


def test_model_run_falls_back_to_other_logs(
    make_library_case: LibraryCaseFactory,
) -> None:
    case = make_library_case()
    assert metadata.read_model_run(case) == metadata.ModelRun()

    _write_log(case, "init_microhh_100.out", "2.0.0-1-gaaaaaaa", mode="init")
    assert metadata.read_model_run(case).versions == ("2.0.0-1-gaaaaaaa",)


def test_global_attributes_describe_case_model_and_chain(
    make_library_case: LibraryCaseFactory,
) -> None:
    case = make_library_case(time=("datetime_utc=2024-07-01 12:00:00",))
    _write_log(case, "run_microhh_101.out", "2.0.2-611-gc5cbdea5-dirty")

    case_metadata = metadata.CaseMetadata.from_case(case)
    attrs = case_metadata.global_attrs

    assert attrs["metadata_version"] == metadata.METADATA_VERSION
    assert attrs["case_id"] == "lib.cbl_weak_u5_0_z0_01"
    assert attrs["case_name"] == "lib"
    assert attrs["start_time_utc"] == "2024-07-01T12:00:00Z"
    assert (attrs["itot"], attrs["xsize"], attrs["dx"]) == (12, 24.0, LIBRARY_DX)
    assert (attrs["utrans"], attrs["vtrans"]) == (0.0, 0.0)
    assert attrs["model"] == "MicroHH"
    assert attrs["model_version"] == "2.0.2-611-gc5cbdea5-dirty"
    assert attrs["model_precision"] == "single"
    assert attrs["slurm_job_ids"] == "101"
    assert attrs["processing_chain_version"] == microhh_processing_chain.__version__
    assert attrs["ini_file"] == "lib.ini"
    assert attrs["ini"] == (case.directory / "lib.ini").read_text()
    assert attrs["ini_sha256"] == metadata.file_sha256(case.directory / "lib.ini")
    assert attrs["sources_file"] == "lib_sources.nc"
    # No input file in this case, and nothing that changes from run to run.
    assert "input_sha256" not in attrs
    assert not {"created", "created_utc", "date_created", "host"} & set(attrs)
    assert "2.0.2-611-gc5cbdea5-dirty" in case_metadata.history
    assert metadata.CaseMetadata.from_case(case) == case_metadata


def test_missing_logs_give_an_unknown_model_version(
    make_library_case: LibraryCaseFactory,
) -> None:
    attrs = metadata.CaseMetadata.from_case(make_library_case()).global_attrs
    assert attrs["model_version"] == "unknown"
    assert attrs["model_precision"] == "unknown"
    assert "start_time_utc" not in attrs


def test_input_file_is_identified_by_its_checksum(
    make_library_case: LibraryCaseFactory,
) -> None:
    case = make_library_case()
    case.initial_conditions_file_path.write_bytes(b"initial conditions")
    attrs = metadata.CaseMetadata.from_case(case).global_attrs
    assert attrs["input_file"] == "lib_input.nc"
    assert attrs["input_sha256"] == metadata.file_sha256(
        case.initial_conditions_file_path
    )


@pytest.mark.parametrize(
    ("variable", "units", "long_name"),
    [
        ("u", "m s-1", "U velocity"),
        ("p", "m2 s-2", "Perturbation pressure divided by density"),
        ("th", "K", "Potential temperature"),
        ("ch4", "kg kg-1", "ch4 mass mixing ratio"),
        ("ch4_path", "kg m-2", "ch4 mass mixing ratio path"),
        ("ch4_ueff", "m s-1", "ch4 mass mixing ratio weighted mean U velocity"),
        ("ch4_bot", "kg kg-1", "ch4 mass mixing ratio at the bottom boundary"),
        (
            "th_fluxbot",
            "K m s-1",
            "Flux of Potential temperature at the bottom boundary",
        ),
        ("u_fluxbot", "m2 s-2", "Flux of U velocity at the bottom boundary"),
        ("vmr", "mol mol-1", "vmr volume mixing ratio"),
        ("vmr_path", "mol mol-1 kg m-2", "vmr volume mixing ratio path"),
    ],
)
def test_variable_attrs(variable: str, units: str, long_name: str) -> None:
    attrs = metadata.variable_attrs(variable, {"ch4": "kg kg-1", "vmr": "mol mol-1"})
    assert attrs["units"] == units
    assert attrs["long_name"] == long_name


def test_tracer_attrs_name_the_gas(make_library_case: LibraryCaseFactory) -> None:
    case_metadata = metadata.CaseMetadata.from_case(make_library_case())
    attrs = case_metadata.variable_attrs("ch4_valve_5m_path")
    assert attrs["units"] == "kg m-2"
    assert attrs["tracer"] == "ch4_valve_5m"
    assert attrs["gas"] == "CH4"
    assert attrs["molar_mass"] == pytest.approx(16.0425)
    assert attrs["molar_mass_units"] == "g mol-1"
    assert "rhoref * ch4_valve_5m * dz" in str(attrs["description"])
    # The wind has no tracer.
    assert "tracer" not in case_metadata.variable_attrs("u")


def test_scalar_units_follow_swvmr(make_library_case: LibraryCaseFactory) -> None:
    swvmr = ["False"] * len(LIBRARY_TRACERS)
    swvmr[2] = "True"
    case_metadata = metadata.CaseMetadata.from_case(make_library_case(swvmr=swvmr))
    assert case_metadata.variable_attrs(LIBRARY_TRACERS[2])["units"] == "mol mol-1"
    assert case_metadata.variable_attrs(LIBRARY_TRACERS[1])["units"] == "kg kg-1"


def test_unknown_units_are_not_guessed(caplog: pytest.LogCaptureFixture) -> None:
    # The logarithm of a gradient and a scalar without a source have no units.
    assert "units" not in metadata.variable_attrs("th_lngrad")
    assert metadata.variable_attrs("dye", scalars=("dye",)) == {
        "long_name": "dye",
        "tracer": "dye",
    }
    with caplog.at_level(logging.WARNING):
        assert metadata.variable_attrs("mystery") == {}
    assert "mystery" in caplog.text


def _write_bare_column(path: Path, variable: str) -> np.ndarray:
    values = np.arange(24, dtype="float32").reshape(2, 3, 4)
    xr.Dataset(
        {variable: (("time", "y", "x"), values)},
        coords={
            "time": ("time", np.array([0.0, 60.0], dtype="float32")),
            "y": ("y", np.arange(3, dtype="float32")),
            "x": ("x", np.arange(4, dtype="float32")),
        },
    ).to_netcdf(path)
    return values


def test_stamp_file_describes_an_existing_file(
    make_library_case: LibraryCaseFactory,
) -> None:
    case = make_library_case()
    path = case.directory / "ch4_valve_5m_path.xy.nc"
    values = _write_bare_column(path, "ch4_valve_5m_path")

    metadata.stamp_file(case, path)
    metadata.stamp_file(case, path)

    with xr.open_dataset(path, decode_times=False) as dataset:
        np.testing.assert_array_equal(dataset["ch4_valve_5m_path"], values)
        assert list(dataset.data_vars) == ["ch4_valve_5m_path"]
        assert dataset["ch4_valve_5m_path"].attrs["units"] == "kg m-2"
        assert dataset["x"].attrs["long_name"] == "x at the cell centre"
        assert dataset.attrs["case_id"] == case.full_name
        assert dataset.attrs["output_type"] == "cross-section xy"
        history = dataset.attrs["history"].splitlines()
    assert len(history) == 2
    assert all("metadata added to the existing file" in line for line in history)


def test_stamp_file_leaves_the_variables_of_other_files_alone(
    make_library_case: LibraryCaseFactory,
) -> None:
    case = make_library_case()
    path = case.directory / "lib.default.0000000.nc"

    metadata.stamp_file(case, path)

    with netCDF4.Dataset(path) as dataset:
        assert dataset.getncattr("model") == "MicroHH"
        assert "output_type" not in dataset.ncattrs()
        assert "long_name" not in dataset["time"].ncattrs()

    with pytest.raises(FileNotFoundError):
        metadata.stamp_file(case, case.directory / "absent.nc")
