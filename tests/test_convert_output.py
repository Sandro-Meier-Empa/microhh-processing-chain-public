"""Tests for the output conversion module and its Slurm job."""

import subprocess
from pathlib import Path
from typing import Optional

import cscs
import numpy as np
import pytest
import xarray as xr

import microhh_processing_chain.initialisation as init
from microhh_processing_chain import convert_output
from microhh_processing_chain import postprocessing as post

ITOT, JTOT, KTOT = 4, 3, 2


SOURCE_GROUP = [
    "[source]",
    "swsource=gaussian",
    "sourcelist=ch4",
    "source_x0=20",
    "source_y0=30",
    "source_z0=5",
    "sigma_x=2",
    "sigma_y=3",
    "sigma_z=1",
    "strength=0.5",
    "swvmr=0",
    "",
]


def _make_case(
    directory: Path, starttime: int = 0, endtime: int = 60, source: bool = False
) -> init.Case:
    """Write a case with a namelist, a grid and dumps of th at 0 and 60 s."""
    directory.mkdir(parents=True)
    (directory / "test.ini").write_text(
        "\n".join(
            [
                *(SOURCE_GROUP if source else []),
                "[grid]",
                f"itot={ITOT}",
                f"jtot={JTOT}",
                f"ktot={KTOT}",
                "xsize=40",
                "ysize=60",
                "zsize=100",
                "",
                "[time]",
                f"starttime={starttime}",
                f"endtime={endtime}",
                "",
                "[dump]",
                "swdump=1",
                "sampletime=60",
                "dumplist=th",
                "",
                "[cross]",
                "swcross=1",
                "sampletime=60",
                "crosslist=ch4_path",
                "",
            ]
        )
    )
    grid = np.concatenate(
        [
            np.arange(ITOT) * 10.0 + 5.0,
            np.arange(ITOT) * 10.0,
            np.arange(JTOT) * 20.0 + 10.0,
            np.arange(JTOT) * 20.0,
            [25.0, 75.0],
            [0.0, 50.0],
        ]
    )
    grid.tofile(directory / "grid.0000000")
    for time in (0, 60):
        np.full(KTOT * JTOT * ITOT, time, dtype=np.float64).tofile(
            directory / f"th.{time:07d}"
        )
        np.full(JTOT * ITOT, time, dtype=np.float64).tofile(
            directory / f"ch4_path.xy.000.{time:07d}"
        )
    return init.read_case(directory)


def _make_setup(cpus_per_task: Optional[int] = 8) -> cscs.AlpsSetup:
    """Create an Eiger setup."""
    return cscs.AlpsSetup(
        cluster="eiger",
        processor="cpu",
        account="test",
        run_time="01:00:00",
        partition="normal",
        cpus_per_task=cpus_per_task,
    )


def test_create_output_defaults_to_ini_lists(tmp_path: Path) -> None:
    case = _make_case(tmp_path / "test.default")
    post_processing = post.PostProcessing(case)

    assert post_processing.create_3d_output() == []
    assert post_processing.create_2d_output() == []
    assert post_processing.create_3d_output(variables=[]) == []

    with xr.open_dataset(case.directory / "th.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 60])
    assert (case.directory / "ch4_path.xy.nc").exists()


def test_switched_off_output_is_not_converted(tmp_path: Path) -> None:
    case = _make_case(tmp_path / "test.off")
    ini = case.directory / "test.ini"
    ini.write_text(
        ini.read_text().replace("swdump=1", "swdump=0").replace("swcross=1", "")
    )

    assert convert_output.main(["--directory", str(case.directory)]) == 0
    assert not (case.directory / "th.nc").exists()
    assert not (case.directory / "ch4_path.xy.nc").exists()

    # Variables that are given are converted all the same.
    assert (
        convert_output.main(["--directory", str(case.directory), "--vars_3d", "th"])
        == 0
    )
    assert (case.directory / "th.nc").exists()


def test_switches_written_as_true_are_on(tmp_path: Path) -> None:
    # MicroHH reads both 1 and true as on.
    case = _make_case(tmp_path / "test.true")
    ini = case.directory / "test.ini"
    ini.write_text(
        ini.read_text()
        .replace("swdump=1", "swdump=true")
        .replace("swcross=1", "swcross=True")
    )

    assert convert_output.main(["--directory", str(case.directory)]) == 0
    assert (case.directory / "th.nc").exists()
    assert (case.directory / "ch4_path.xy.nc").exists()


def test_main_converts_and_appends(tmp_path: Path) -> None:
    case = _make_case(tmp_path / "test.cli")

    assert convert_output.main(["--directory", str(case.directory)]) == 0

    np.full(KTOT * JTOT * ITOT, 120.0).tofile(case.directory / "th.0000120")
    np.full(JTOT * ITOT, 120.0).tofile(case.directory / "ch4_path.xy.000.0000120")
    ini = case.directory / "test.ini"
    ini.write_text(
        ini.read_text()
        .replace("starttime=0", "starttime=60")
        .replace("endtime=60", "endtime=120")
    )

    assert convert_output.main(["--directory", str(case.directory), "--append"]) == 0
    with xr.open_dataset(case.directory / "th.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 60, 120])
        np.testing.assert_allclose(ds["th"].mean(("z", "y", "x")), [0, 60, 120])
    with xr.open_dataset(case.directory / "ch4_path.xy.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [0, 60, 120])


def test_main_selects_variables_and_times(tmp_path: Path) -> None:
    case = _make_case(tmp_path / "test.select")

    code = convert_output.main(
        [
            "--directory",
            str(case.directory),
            "--vars_3d",
            "th",
            "--vars_2d",
            "none",
            "--start_time",
            "60",
            "--sample_time_3d",
            "60",
        ]
    )

    assert code == 0
    assert not (case.directory / "ch4_path.xy.nc").exists()
    with xr.open_dataset(case.directory / "th.nc", decode_times=False) as ds:
        np.testing.assert_allclose(ds["time"], [60])


def test_main_fails_for_missing_variable(tmp_path: Path) -> None:
    case = _make_case(tmp_path / "test.missing")

    code = convert_output.main(
        ["--directory", str(case.directory), "--vars_3d", "qt", "--vars_2d", "none"]
    )

    assert code == 1


def test_main_rejects_append_with_overwrite(tmp_path: Path) -> None:
    case = _make_case(tmp_path / "test.both")

    with pytest.raises(SystemExit):
        convert_output.main(
            ["--directory", str(case.directory), "--append", "--overwrite"]
        )


def test_script_for_several_cases(tmp_path: Path) -> None:
    cases = [_make_case(tmp_path / f"test.case{i}") for i in (1, 2)]

    job = post.submit_output_conversion(cases, _make_setup(), start_job=False)

    script = job.path.read_text()
    assert job.path == tmp_path / "convert_output.sbatch"
    assert script.count("-m microhh_processing_chain.convert_output") == 2
    for case in cases:
        assert f"--directory {case.directory}" in script
    # Without arguments, the variables and times come from each .ini file.
    for flag in ("--vars_3d", "--vars_2d", "--start_time", "--append"):
        assert flag not in script
    # 8 CPUs over 2 cases give 4 workers per case.
    assert "--nprocs 4" in script
    assert 'wait "$pid" || rc=1' in script
    assert "--dependency" not in script


def test_script_with_selection_and_restart(tmp_path: Path) -> None:
    case = _make_case(tmp_path / "test.restart")
    old = tmp_path / "old"

    job = post.submit_output_conversion(
        case,
        _make_setup(cpus_per_task=None),
        vars_3d=["th", "u"],
        vars_2d=[],
        start_time=0,
        end_time=64800,
        sample_time_3d=900,
        restart=True,
        existing_output=old,
        start_job=False,
    )

    script = job.path.read_text()
    assert job.path == case.directory / "convert_output.sbatch"
    assert "--vars_3d th u" in script
    assert "--vars_2d none" in script
    assert "--start_time 0.0" in script
    assert "--end_time 64800.0" in script
    assert "--sample_time_3d 900.0" in script
    assert "--sample_time_2d" not in script
    assert "--nprocs 1" in script
    assert "--append" in script
    assert f"--output_directory {old}" in script


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"existing_output": "old"}, "only used with 'restart'"),
        ({"restart": True, "overwrite": True}, "cannot both be set"),
        ({"restart": True, "existing_output": ["a"]}, "one directory per case"),
        ({"restart": True, "existing_output": ["a", "a"]}, "more than once"),
    ],
)
def test_submit_output_conversion_validates(
    tmp_path: Path, kwargs: dict, match: str
) -> None:
    cases = [_make_case(tmp_path / f"test.case{i}") for i in (1, 2)]

    with pytest.raises(ValueError, match=match):
        post.submit_output_conversion(cases, _make_setup(), start_job=False, **kwargs)


def test_script_uses_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The job changes its directory, so relative paths would not be found.
    monkeypatch.chdir(tmp_path)
    case = _make_case(Path("runs/test.relative"))

    job = post.submit_output_conversion(
        case, _make_setup(), restart=True, existing_output="old", start_job=False
    )

    script = job.path.read_text()
    directory = tmp_path / "runs" / "test.relative"
    assert job.path == directory / "convert_output.sbatch"
    assert f"#SBATCH --chdir={directory}\n" in script
    assert f"--directory {directory} " in script
    assert f"--output_directory {tmp_path / 'old'}" in script


@pytest.mark.parametrize(("failing", "status"), [("none", 0), ("case1", 1)])
def test_script_fails_if_one_case_fails(
    tmp_path: Path, failing: str, status: int
) -> None:
    cases = [_make_case(tmp_path / f"test.case{i}") for i in (1, 2)]
    fake_python = tmp_path / "python"
    fake_python.write_text(
        f'#!/usr/bin/env bash\ncase "$*" in *{failing}*) exit 1 ;; esac\n'
    )
    fake_python.chmod(0o755)

    job = post.submit_output_conversion(
        cases, _make_setup(), python_path=fake_python, start_job=False
    )
    result = subprocess.run(["bash", str(job.path)], check=False, capture_output=True)

    assert result.returncode == status


def test_submit_output_conversion_passes_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _make_case(tmp_path / "test.dependency")
    simulation = cscs.SlurmJob(tmp_path / "run.sbatch", job_id=123, cluster="eiger")
    commands = []

    def fake_run_command(cmd: list[str], **_: object) -> str:
        commands.append(cmd)
        return "Submitted batch job 456"

    monkeypatch.setattr("cscs.slurm.run_command", fake_run_command)

    job = post.submit_output_conversion(case, _make_setup(), after=simulation)

    assert job.job_id == 456
    assert "--dependency=afterok:123" in commands[-1]
    assert commands[-1][-1] == str(job.path)


def test_main_writes_self_describing_files(tmp_path: Path) -> None:
    case = _make_case(tmp_path / "test.described", source=True)
    (case.directory / "run_microhh_77.out").write_text(
        "Microhh git-hash: 2.0.2-611-gc5cbdea5-dirty\nSimulation mode: run\n"
    )

    assert convert_output.main(["--directory", str(case.directory)]) == 0

    with xr.open_dataset(case.directory / "ch4_path.xy.nc", decode_times=False) as ds:
        # The tracer and nothing else: no wind and no sources.
        assert list(ds.data_vars) == ["ch4_path"]
        assert set(ds.coords) == {"time", "y", "x"}
        assert ds["ch4_path"].attrs["units"] == "kg m-2"
        assert ds["ch4_path"].attrs["tracer"] == "ch4"
        assert ds["ch4_path"].attrs["gas"] == "CH4"
        assert ds["time"].attrs["units"] == "seconds since start"
        assert ds.attrs["case_id"] == "test.described"
        assert ds.attrs["model_version"] == "2.0.2-611-gc5cbdea5-dirty"
        assert ds.attrs["slurm_job_ids"] == "77"
        assert ds.attrs["output_type"] == "cross-section xy"
        assert ds.attrs["sources_file"] == "test_sources.nc"
        assert ds.attrs["ini"] == (case.directory / "test.ini").read_text()
        assert "converted times 0 to 60 s" in ds.attrs["history"]
        column_attrs = dict(ds.attrs)
    with xr.open_dataset(case.directory / "th.nc", decode_times=False) as ds:
        assert ds["th"].attrs["units"] == "K"
        assert ds.attrs["output_type"] == "3d"
        assert "tracer" not in ds["th"].attrs

    with xr.open_dataset(case.directory / "test_sources.nc") as ds:
        assert ds["source"].values.tolist() == [0]
        assert ds["tracer"].values.tolist() == ["ch4"]
        assert ds["emission_rate"].values.tolist() == [0.5]
        assert ds.attrs["output_type"] == "sources"
        # The files of one case are joined by the case and the tracer.
        for key in ("case_id", "model_version", "ini_sha256"):
            assert ds.attrs[key] == column_attrs[key]


def test_sources_file_is_kept_unless_overwritten(tmp_path: Path) -> None:
    case = _make_case(tmp_path / "test.sources", source=True)
    sources_file = case.directory / "test_sources.nc"

    assert convert_output.write_sources_file(case) == []
    kept = sources_file.read_bytes()
    ini = case.directory / "test.ini"
    ini.write_text(ini.read_text().replace("strength=0.5", "strength=2"))
    case = init.read_case(case.directory)

    assert convert_output.write_sources_file(case) == []
    assert sources_file.read_bytes() == kept
    assert convert_output.write_sources_file(case, overwrite=True) == []
    with xr.open_dataset(sources_file) as ds:
        assert ds["emission_rate"].values.tolist() == [2.0]

    other = tmp_path / "elsewhere"
    assert convert_output.write_sources_file(case, other) == []
    assert (other / "test_sources.nc").is_file()


def test_case_without_sources_gets_no_sources_file(tmp_path: Path) -> None:
    case = _make_case(tmp_path / "test.plain")
    assert convert_output.main(["--directory", str(case.directory)]) == 0
    assert not (case.directory / "test_sources.nc").exists()
    with xr.open_dataset(case.directory / "ch4_path.xy.nc", decode_times=False) as ds:
        assert "sources_file" not in ds.attrs


def test_main_fails_if_the_sources_cannot_be_described(tmp_path: Path) -> None:
    case = _make_case(tmp_path / "test.broken", source=True)
    ini = case.directory / "test.ini"
    # A 3D source needs its metadata file, which is missing here.
    ini.write_text(ini.read_text().replace("swsource=gaussian", "swsource=3d"))

    assert convert_output.main(["--directory", str(case.directory)]) == 1
    assert not (case.directory / "test_sources.nc").exists()
