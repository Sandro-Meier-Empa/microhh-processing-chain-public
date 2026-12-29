"""Tests for the pre-processing helpers."""

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Union

import cscs
import numpy as np
import pytest

import microhh_processing_chain.initialisation as init
from microhh_processing_chain import preprocessing as pre
from microhh_processing_chain.enums import RunMode
from microhh_processing_chain.namelist import Namelist

_LOGGER_NAME = "microhh_processing_chain.preprocessing"


def _make_case(tmp_path: Path, wallclocklimit: Optional[str] = None) -> init.Case:
    """Create a case directory holding a minimal INI file."""
    case_directory = tmp_path / "test.wallclock"
    case_directory.mkdir()

    lines = ["[master]", "npx=1", "npy=1"]
    if wallclocklimit is not None:
        lines.append(f"wallclocklimit={wallclocklimit}")
    lines += ["", "[time]", "starttime=0", "endtime=3600", ""]
    (case_directory / "test.ini").write_text("\n".join(lines))

    return init.read_case(case_directory)


def _make_setup(run_time: str) -> cscs.AlpsSetup:
    """Create an Alps setup with the given Slurm run time."""
    return cscs.AlpsSetup(
        cluster="eiger",
        processor="cpu",
        account="test",
        run_time=run_time,
        partition="normal",
    )


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """Return the warnings logged by the pre-processing module."""
    return [
        record
        for record in caplog.records
        if record.name == _LOGGER_NAME and record.levelno >= logging.WARNING
    ]


def test_missing_wallclock_limit_is_set_from_slurm_run_time(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case = _make_case(tmp_path)
    alps_setup = _make_setup("03:20:00")

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._sync_wallclock_limit(case, alps_setup)
        # The written value must compare equal to the Slurm run time when the
        # case is set up again.
        pre._sync_wallclock_limit(case, alps_setup)

    expected = 12000.0 / 3600.0
    assert case.config["master"]["wallclocklimit"] == expected
    on_disk = Namelist(case.ini_file_path)
    assert on_disk["master"]["wallclocklimit"] == expected
    assert on_disk["master"]["npx"] == 1
    assert on_disk["time"]["endtime"] == 3600
    assert not _warnings(caplog)


@pytest.mark.parametrize(
    ("old_limit", "run_time", "expected"),
    [
        ("3", "24:00:00", 24.0),
        ("12", "06:00:00", 6.0),
        ("soon", "06:00:00", 6.0),
    ],
)
def test_existing_wallclock_limit_follows_slurm_run_time(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    old_limit: str,
    run_time: str,
    expected: float,
) -> None:
    # Regression: the limit of an earlier, shorter run stopped a longer one.
    case = _make_case(tmp_path, wallclocklimit=old_limit)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._sync_wallclock_limit(case, _make_setup(run_time))

    assert case.config["master"]["wallclocklimit"] == expected
    assert Namelist(case.ini_file_path)["master"]["wallclocklimit"] == expected
    assert not _warnings(caplog)


def test_unchanged_wallclock_limit_does_not_rewrite_ini(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _make_case(tmp_path, wallclocklimit="6")

    def fail(*args: object, **kwargs: object) -> None:
        pytest.fail("The INI file must not be rewritten.")

    monkeypatch.setattr(case, "modify_ini", fail)
    pre._sync_wallclock_limit(case, _make_setup("06:00:00"))


def test_short_run_time_removes_existing_wallclock_limit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case = _make_case(tmp_path, wallclocklimit="24")

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._sync_wallclock_limit(case, _make_setup("00:30:00"))

    on_disk = Namelist(case.ini_file_path)
    assert case.config.get("master", "wallclocklimit", None) is None
    assert on_disk.groups == {
        "master": {"npx": 1, "npy": 1},
        "time": {"starttime": 0, "endtime": 3600},
    }
    assert len(_warnings(caplog)) == 1


def test_minimum_run_time_sets_wallclock_limit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case = _make_case(tmp_path)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._sync_wallclock_limit(case, _make_setup("02:00:00"))

    assert case.config["master"]["wallclocklimit"] == 2.0
    assert not _warnings(caplog)


@pytest.mark.parametrize("run_time", ["00:10:00", "00:15:00", "01:59:59"])
def test_short_run_time_is_not_set(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, run_time: str
) -> None:
    case = _make_case(tmp_path)
    ini_before = case.ini_file_path.read_text()

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._sync_wallclock_limit(case, _make_setup(run_time))

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "Not using 'wallclocklimit'" in warnings[0].getMessage()
    assert case.config.get("master", "wallclocklimit", None) is None
    assert case.ini_file_path.read_text() == ini_before


@pytest.mark.parametrize(
    ("wallclock_limit", "minutes"), [(0.5, 38), (1.5, 98), (2.0, 120), (5.5, 330)]
)
def test_wallclock_limit_override(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    wallclock_limit: float,
    minutes: float,
) -> None:
    # Below 2 h, 8 of the 10 minutes MicroHH keeps in reserve are added.
    case = _make_case(tmp_path, wallclocklimit="12")

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._sync_wallclock_limit(case, _make_setup("06:00:00"), wallclock_limit)

    on_disk = Namelist(case.ini_file_path)["master"]["wallclocklimit"]
    assert on_disk == pytest.approx(minutes / 60.0)
    assert case.config["master"]["wallclocklimit"] == on_disk
    assert not _warnings(caplog)


def test_wallclock_limit_override_applies_to_short_slurm_run_time(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case = _make_case(tmp_path)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._sync_wallclock_limit(case, _make_setup("00:30:00"), 0.5)

    assert case.config["master"]["wallclocklimit"] == pytest.approx(38.0 / 60.0)
    assert not _warnings(caplog)


def test_wallclock_limit_override_longer_than_slurm_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case = _make_case(tmp_path)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._sync_wallclock_limit(case, _make_setup("06:00:00"), 12.0)

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "shorter than the wall clock limit" in warnings[0].getMessage()
    assert case.config["master"]["wallclocklimit"] == 12.0


@pytest.mark.parametrize("wallclock_limit", [-1.0, 0.0, 2.0 / 60.0])
def test_too_short_wallclock_limit_override_raises(
    tmp_path: Path, wallclock_limit: float
) -> None:
    case = _make_case(tmp_path, wallclocklimit="6")

    with pytest.raises(ValueError, match="'wallclock_limit'"):
        pre._sync_wallclock_limit(case, _make_setup("06:00:00"), wallclock_limit)

    assert Namelist(case.ini_file_path)["master"]["wallclocklimit"] == 6


def _make_pre_processing(case: init.Case) -> pre.PreProcessing:
    """Create a PreProcessing without the executable checks of __init__."""
    pre_processing = pre.PreProcessing.__new__(pre.PreProcessing)
    pre_processing.case = case
    pre_processing.alps_setup = _make_setup("01:00:00")
    pre_processing._validated = False
    return pre_processing


def test_validate_passes_wallclock_limit_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _make_case(tmp_path)
    pre_processing = _make_pre_processing(case)
    # The minimal INI file has no grid; only the wall clock part of validate() runs.
    checks = {name for name in dir(pre.PreProcessing) if name.startswith("_check_")}
    for name in (checks - {"_check_ini_setup_valid"}) | {"_adjust_mpi_settings"}:
        monkeypatch.setattr(pre_processing, name, lambda: None)

    pre_processing.validate(wallclock_limit=0.75)
    assert case.config["master"]["wallclocklimit"] == pytest.approx(53.0 / 60.0)

    pre_processing.validate()
    assert case.config.get("master", "wallclocklimit", None) is None


def test_3d_source_check_keeps_sourcelist(tmp_path: Path) -> None:
    # Regression: 'me', 'te' and 'qe' were added to the sourcelist of the case.
    case = _make_case(tmp_path)
    case.modify_ini(
        {
            "source": {
                "swsource": "3d",
                "sourcelist": ["co2", "co"],
                "swheat": True,
                "swmoisture": True,
            }
        }
    )
    for name in ("co2", "co", "me", "te", "qe"):
        (case.directory / f"{name}_emission.0000000").touch()

    _make_pre_processing(case)._check_source_setup()

    assert case.config["source"]["sourcelist"] == ["co2", "co"]


@pytest.mark.parametrize("name", ["me", "te", "qe"])
def test_3d_source_list_rejects_heat_and_moisture_names(
    tmp_path: Path, name: str
) -> None:
    case = _make_case(tmp_path)
    case.modify_ini({"source": {"swsource": "3d", "sourcelist": ["co2", name]}})

    with pytest.raises(ValueError, match="'swheat' and 'swmoisture'"):
        _make_pre_processing(case)._check_source_setup()


def test_modify_ini_removes_emptied_group(tmp_path: Path) -> None:
    # Regression: the empty [source] header left behind still ran the source checks.
    case = _make_case(tmp_path)
    case.modify_ini({"source": {"swsource": "3d", "sourcelist": "co2"}})

    case.modify_ini({"source": {"swsource": None, "sourcelist": None}})
    case.modify_ini({"master": {"wallclocklimit": None}, "time": {"endtime": None}})

    assert "source" not in case.config.groups
    assert "[source]" not in case.ini_file_path.read_text()
    # Groups that keep a variable stay.
    assert case.config["master"] == {"npx": 1, "npy": 1}
    assert case.config["time"] == {"starttime": 0}
    _make_pre_processing(case)._check_source_setup()


def _make_gridded_case(tmp_path: Path) -> init.Case:
    """Create a case with a small grid, for the restart files."""
    case = _make_case(tmp_path)
    case.modify_ini({"grid": {"itot": 4, "jtot": 3, "ktot": 2}})
    return case


def _write_restart(
    case: init.Case,
    timestr: str,
    names: tuple[str, ...],
    dtype: type = np.float32,
) -> None:
    """Create ``time.<timestr>`` and restart fields of the size of the grid."""
    grid = case.config["grid"]
    cells = grid["itot"] * grid["jtot"] * grid["ktot"]
    (case.directory / f"time.{timestr}").touch()
    for name in names:
        np.zeros(cells, dtype=dtype).tofile(case.directory / f"{name}.{timestr}")


def test_get_restart_time_returns_latest_up_to_target(tmp_path: Path) -> None:
    case = _make_gridded_case(tmp_path)
    for timestr in ("0000000", "0003600", "0007200"):
        _write_restart(case, timestr, ("u", "v", "w"))
    (case.directory / "time.nc").touch()
    pre_processing = _make_pre_processing(case)

    assert pre_processing.get_restart_time() == 7200
    assert pre_processing.get_restart_time(target=7200) == 7200
    assert pre_processing.get_restart_time(target=7199) == 3600


def test_get_restart_time_uses_iotimeprec(tmp_path: Path) -> None:
    case = _make_gridded_case(tmp_path)
    case.modify_ini({"time": {"iotimeprec": -1}})
    _write_restart(case, "0000003", ("u", "v", "w"))

    # 3 * 0.1 is 0.30000000000000004, unlike the start time in the INI file
    assert _make_pre_processing(case).get_restart_time() == 0.3


def test_get_restart_time_skips_incomplete_restart(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case = _make_gridded_case(tmp_path)
    case.modify_ini({"fields": {"slist": ["co2", "co"]}})
    _write_restart(case, "0003600", ("u", "v", "w", "co2", "co"))
    _write_restart(case, "0007200", ("u", "v", "w", "co2"))

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        assert _make_pre_processing(case).get_restart_time() == 3600

    assert "no file of co." in _warnings(caplog)[0].getMessage()


def _make_continuation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log_age: float
) -> pre.PreProcessing:
    """Create a run that stopped at 1830 s, with restarts at 0, 900 and 1800 s.

    The restart at 1800 s is incomplete, as left by a job killed while saving.
    """
    case = _make_gridded_case(tmp_path)
    case.modify_ini({"thermo": {"swthermo": "dry"}})
    for timestr in ("0000000", "0000900"):
        _write_restart(case, timestr, ("u", "v", "w", "th"))
    _write_restart(case, "0001800", ("u", "v", "w"))

    log = case.out_file_path
    log.write_text("ITER TIME\n0 0\n610 1830\n")
    modified = log.stat().st_mtime - log_age
    os.utime(log, (modified, modified))

    pre_processing = _make_pre_processing(case)
    # validate() checks the build and the full setup; only the restart is under test
    monkeypatch.setattr(pre_processing, "_check_ini_setup_valid", lambda *_: None)
    return pre_processing


def test_prepare_continuation_restarts_from_last_complete_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pre_processing = _make_continuation(tmp_path, monkeypatch, log_age=3600.0)

    restart_time = pre_processing.prepare_continuation(end_time=7200.0)

    assert restart_time == 900.0
    time = init.read_case(pre_processing.case.directory).config["time"]
    assert time["starttime"] == 900
    assert time["endtime"] == 7200.0
    assert pre_processing._validated
    assert pre_processing._restart_time == 900.0


def test_prepare_continuation_gives_a_rerun_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pre_processing = _make_continuation(tmp_path, monkeypatch, log_age=3600.0)
    modes = []
    monkeypatch.setattr(
        pre,
        "_get_microhh_run_commands",
        lambda **kwargs: modes.append(kwargs["mode"]) or [],
    )
    monkeypatch.setattr(pre.cscs, "SlurmJob", lambda **_: None)
    pre_processing.microhh_executable_path = Path("microhh")
    pre_processing.jobreport_path = None

    pre_processing.prepare_continuation()
    pre_processing.create_run_script()

    assert modes == [RunMode.RERUN]


def test_prepare_continuation_keeps_the_end_time_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pre_processing = _make_continuation(tmp_path, monkeypatch, log_age=3600.0)

    pre_processing.prepare_continuation()

    assert pre_processing.case.config["time"]["endtime"] == 3600


def test_prepare_continuation_refuses_a_running_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pre_processing = _make_continuation(tmp_path, monkeypatch, log_age=10.0)

    with pytest.raises(RuntimeError, match="is running"):
        pre_processing.prepare_continuation()

    assert pre_processing.case.config["time"]["starttime"] == 0


def test_prepare_continuation_needs_time_left_to_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pre_processing = _make_continuation(tmp_path, monkeypatch, log_age=3600.0)

    with pytest.raises(ValueError, match="not before the end time"):
        pre_processing.prepare_continuation(end_time=900.0)

    assert pre_processing.case.config["time"]["starttime"] == 0


def test_get_restart_time_needs_all_prognostic_scalars(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Regression: only u, v, w and the scalars of slist were looked for.
    case = _make_gridded_case(tmp_path)
    case.modify_ini({"thermo": {"swthermo": "dry"}, "diff": {"swdiff": "tke2"}})
    _write_restart(case, "0003600", ("u", "v", "w", "th", "sgstke"))
    _write_restart(case, "0007200", ("u", "v", "w", "th"))
    _write_restart(case, "0010800", ("u", "v", "w", "sgstke"))

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        assert _make_pre_processing(case).get_restart_time() == 3600

    messages = sorted(record.getMessage() for record in _warnings(caplog))
    assert "at 7200 s" in messages[1] and "no file of sgstke." in messages[1]
    assert "at 10800 s" in messages[0] and "no file of th." in messages[0]


def test_get_restart_time_skips_restart_with_short_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Regression: a file cut short by a killed job counted as complete.
    case = _make_gridded_case(tmp_path)
    _write_restart(case, "0003600", ("u", "v", "w"), dtype=np.float64)
    _write_restart(case, "0007200", ("u", "v", "w"), dtype=np.float64)
    with (case.directory / "w.0007200").open("r+b") as file:
        file.truncate(40)

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        assert _make_pre_processing(case).get_restart_time() == 3600

    assert "the file of w does not have the size" in _warnings(caplog)[0].getMessage()


def test_get_restart_time_skips_restart_of_mixed_precision(tmp_path: Path) -> None:
    case = _make_gridded_case(tmp_path)
    _write_restart(case, "0003600", ("u", "v"))
    _write_restart(case, "0003600", ("w",), dtype=np.float64)

    with pytest.raises(FileNotFoundError, match="No complete restart in"):
        _make_pre_processing(case).get_restart_time()


def test_get_restart_time_without_restart_raises(tmp_path: Path) -> None:
    case = _make_gridded_case(tmp_path)
    pre_processing = _make_pre_processing(case)

    with pytest.raises(FileNotFoundError, match="No complete restart in"):
        pre_processing.get_restart_time()

    _write_restart(case, "0003600", ("u", "v", "w"))
    with pytest.raises(FileNotFoundError, match="at or before 60 s"):
        pre_processing.get_restart_time(target=60)


def _run_bash(
    tmp_path: Path, fakes: str, commands: list[str], env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run job script commands in bash after the definitions in `fakes`."""
    script = tmp_path / "run.sh"
    script.write_text(fakes + "\n".join(commands) + "\n")
    return subprocess.run(
        [shutil.which("bash") or "bash", str(script)],
        env={"PATH": "/usr/bin:/bin", **env},
        capture_output=True,
        text=True,
        check=False,
    )


def _make_gpu_setup(
    gpus_per_node: int = 1, cpus_per_task: Optional[int] = None
) -> cscs.AlpsSetup:
    """Create an Alps setup with GPUs, by default a single one."""
    return cscs.AlpsSetup(
        cluster="santis",
        processor="gpu",
        account="test",
        run_time="10:00:00",
        partition="normal",
        gpus_per_node=gpus_per_node,
        cpus_per_task=cpus_per_task,
    )


@pytest.mark.parametrize("jobreport_path", [None, "/opt/jobreport"])
def test_single_run_command_changes_into_case_directory(
    tmp_path: Path, jobreport_path: Optional[str]
) -> None:
    case = _make_case(tmp_path)
    case.scratch_path = tmp_path / "case_dir"

    commands = pre._get_single_run_command(
        ["init", "run"], case=case, jobreport_path=jobreport_path
    )

    prefix = f"srun --chdir={case.scratch_path} "
    assert all(command.startswith(prefix) for command in commands[:2])
    assert commands[0] == f"{prefix}{case.scratch_path}/microhh init test"
    if jobreport_path is None:
        assert commands[1:] == [f"{prefix}{case.scratch_path}/microhh run test"]
    else:
        assert commands[1:] == [
            f"{prefix}{jobreport_path} -- {case.scratch_path}/microhh run test",
            "status=$?",
            f"{jobreport_path} print {case.scratch_path}/jobreport_${{SLURM_JOB_ID}}",
            "exit $status",
        ]


@pytest.mark.parametrize("status", [0, 3])
def test_single_run_with_jobreport_keeps_exit_status(
    tmp_path: Path, status: int
) -> None:
    # The report is printed last; its status must not hide a failed run.
    case = _make_case(tmp_path)
    commands = pre._get_single_run_command(
        ["run"], case=case, jobreport_path="jobreport"
    )
    fakes = f'srun() {{ return {status}; }}\njobreport() {{ echo "$@"; }}\n'

    result = _run_bash(tmp_path, fakes, commands, {"SLURM_JOB_ID": "42"})

    assert result.returncode == status
    assert result.stdout == f"print {case.scratch_path}/jobreport_42\n"


def test_single_run_command_requests_cpus(tmp_path: Path) -> None:
    case = _make_case(tmp_path)
    case.scratch_path = tmp_path / "case_dir"

    commands = pre._get_single_run_command(["run"], case=case, cpus_per_task=72)

    assert commands == [
        f"srun --cpus-per-task=72 --chdir={case.scratch_path} "
        f"{case.scratch_path}/microhh run test"
    ]


def test_cpus_per_case_of_gpu_setup_are_the_cores_of_one_gpu() -> None:
    setup = _make_gpu_setup()

    assert pre._cpus_per_case(setup) == setup.cpus_per_gpu
    assert pre._cpus_per_case(setup) is not None


def test_cpus_per_case_prefers_cpus_per_task_of_setup() -> None:
    assert pre._cpus_per_case(_make_gpu_setup(cpus_per_task=32)) == 32


def test_cpus_per_case_of_cpu_setup_is_none() -> None:
    assert pre._cpus_per_case(_make_setup("01:00:00")) is None


def test_multiple_cases_require_cpus_per_case(tmp_path: Path) -> None:
    case = _make_case(tmp_path)

    with pytest.raises(ValueError, match="cpus_per_task_per_case is required"):
        pre._get_microhh_run_commands([case, case], mode="restart")


def test_multi_run_script_with_two_cases_takes_cpus_from_setup(tmp_path: Path) -> None:
    case = _make_case(tmp_path)
    case.scratch_path = tmp_path / "case_dir"
    case.scratch_path.mkdir()
    setup = _make_gpu_setup(gpus_per_node=2)

    slurm_job = pre.create_multi_run_script(
        [case, case], setup, scratch_path=tmp_path, mode="restart"
    )

    script = Path(slurm_job.path).read_text().splitlines()
    step_args = [line for line in script if "local step_args=" in line]
    assert len(step_args) == 1
    assert f" --cpus-per-task={setup.cpus_per_gpu} " in step_args[0]
    srun_lines = [line for line in script if line.lstrip().startswith("srun ")]
    assert len(srun_lines) == 1


def _make_multi_node_cases(tmp_path: Path, ncases: int) -> list[init.Case]:
    """Create cases that share one INI file but run in separate directories."""
    base = _make_case(tmp_path)
    cases = []
    for i in range(ncases):
        case = init.read_case(base.directory)
        case.scratch_path = tmp_path / f"case_{i:02d}"
        case.scratch_path.mkdir()
        cases.append(case)
    return cases


def _make_multi_node_setup(nodes: int, gpus_per_node: int = 4) -> cscs.AlpsSetup:
    """Create a Säntis GPU setup spanning several nodes."""
    return cscs.AlpsSetup(
        cluster="santis",
        processor="gpu",
        account="test",
        run_time="10:00:00",
        partition="normal",
        nodes=nodes,
        gpus_per_node=gpus_per_node,
        cpus_per_task=72,
    )


@pytest.mark.parametrize(
    ("mode", "phases"), [("run", ["init", "run"]), ("restart", ["run"])]
)
def test_multi_run_script_spreads_cases_over_nodes(
    tmp_path: Path, mode: str, phases: list[str]
) -> None:
    cases = _make_multi_node_cases(tmp_path, 20)
    setup = _make_multi_node_setup(nodes=5)

    slurm_job = pre.create_multi_run_script(
        cases, setup, scratch_path=tmp_path, mode=mode, jobreport_path="/opt/jr"
    )

    script = Path(slurm_job.path).read_text()
    lines = script.splitlines()
    assert Path(slurm_job.path).name == f"{mode}_microhh_20x.sbatch"
    assert "#SBATCH --nodes=5" in lines
    assert "#SBATCH --gpus-per-node=4" in lines
    assert 'NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))' in lines
    assert "GPUS_PER_NODE=4" in lines
    for case in cases:
        assert f'    "{case.scratch_path}"' in lines
    assert '    local node="${NODES[$((i / GPUS_PER_NODE))]}"' in lines
    assert "--exclusive --nodes=1 --ntasks=1" in script
    assert '--nodelist="$node"' in script
    assert "--cpus-per-task=72 --gres=gpu:1" in script
    assert "for i in {0..19}; do" in lines

    srun_lines = [line for line in lines if line.lstrip().startswith("srun ")]
    assert len(srun_lines) == len(phases)
    for srun_line, phase in zip(srun_lines, phases):
        assert f'--output="$dir/{phase}_microhh_%j.out"' in srun_line
        assert srun_line.endswith(f"./microhh {phase} test") or srun_line.endswith(
            f"./microhh {phase} test || return 1"
        )
    # Only the last phase is wrapped by jobreport; earlier ones stop the case
    assert "/opt/jr -- ./microhh run test" in srun_lines[-1]
    for srun_line in srun_lines[:-1]:
        assert srun_line.endswith("|| return 1")
        assert "/opt/jr" not in srun_line

    # The job fails if any case fails
    assert '    wait "$pid" || status=1' in lines
    assert lines[-1] == "exit $status"


def test_multi_run_script_takes_job_name_and_wallclock_limit(tmp_path: Path) -> None:
    cases = _make_multi_node_cases(tmp_path, 4)

    slurm_job = pre.create_multi_run_script(
        cases,
        _make_multi_node_setup(nodes=1),
        scratch_path=tmp_path,
        job_name="plumes",
        wallclock_limit=1.0,
    )

    assert Path(slurm_job.path).name == "run_microhh_4x.sbatch"
    assert "#SBATCH --job-name=plumes" in Path(slurm_job.path).read_text().splitlines()
    for case in cases:
        assert case.config["master"]["wallclocklimit"] == pytest.approx(68.0 / 60.0)


# Stand in for scontrol and srun: srun records the phase in the case directory
# and fails with status 3 in the directories listed in FAIL_DIRS.
_FAKE_SRUN = """scontrol() {
    echo nid001
}
srun() {
    local dir
    for arg in "$@"; do
        case "$arg" in --chdir=*) dir="${arg#--chdir=}" ;; esac
    done
    local phase="${@: -2:1}"
    touch "$dir/$phase.started"
    for fail in $FAIL_DIRS; do
        [ "$dir" = "$fail" ] && return 3
    done
    return 0
}
"""


@pytest.mark.parametrize("failing", [[], [0], [2], [1, 3]])
def test_multi_run_fails_if_a_case_fails(tmp_path: Path, failing: list[int]) -> None:
    # The job status decides whether an `afterok` dependency starts.
    cases = _make_multi_node_cases(tmp_path, 4)
    commands = pre._get_multi_run_commands(
        ["init", "run"], cases, cpus_per_task_per_case=72, gpus_per_node=4
    )
    fail_dirs = " ".join(str(cases[index].scratch_path) for index in failing)

    result = _run_bash(tmp_path, _FAKE_SRUN, commands, {"FAIL_DIRS": fail_dirs})

    assert result.returncode == (1 if failing else 0), result.stderr
    for index, case in enumerate(cases):
        assert (case.scratch_path / "init.started").exists()
        # A failed phase skips the later phases of that case only.
        assert (case.scratch_path / "run.started").exists() == (index not in failing)


def test_multi_run_script_rejects_more_cases_than_gpus(tmp_path: Path) -> None:
    cases = _make_multi_node_cases(tmp_path, 9)

    with pytest.raises(ValueError, match="9 cases exceed the 8 GPUs"):
        pre.create_multi_run_script(
            cases, _make_multi_node_setup(nodes=2), scratch_path=tmp_path
        )


def test_multi_run_script_warns_about_idle_gpus(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cases = _make_multi_node_cases(tmp_path, 6)

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        pre.create_multi_run_script(
            cases, _make_multi_node_setup(nodes=2), scratch_path=tmp_path
        )

    assert any("use only 6 of the 8" in r.getMessage() for r in _warnings(caplog))


def test_multiple_cases_require_gpus_per_node(tmp_path: Path) -> None:
    case = _make_case(tmp_path)

    with pytest.raises(ValueError, match="gpus_per_node is required"):
        pre._get_microhh_run_commands(
            [case, case], mode="restart", cpus_per_task_per_case=4
        )


def test_multi_run_script_with_one_case_runs_in_case_directory(tmp_path: Path) -> None:
    # Regression: with a single case, the sbatch script runs from the shared
    # scratch directory, so MicroHH could not find the case INI file. Without
    # --cpus-per-task, Slurm bound MicroHH to one of the cores of the GPU.
    case = _make_case(tmp_path)
    case.scratch_path = tmp_path / "case_dir"
    case.scratch_path.mkdir()

    setup = _make_gpu_setup()

    slurm_job = pre.create_multi_run_script(
        [case], setup, scratch_path=tmp_path, mode="restart"
    )

    script = Path(slurm_job.path).read_text().splitlines()
    assert f"#SBATCH --chdir={tmp_path}" in script
    srun_lines = [line for line in script if line.startswith("srun")]
    assert srun_lines == [
        f"srun --cpus-per-task={setup.cpus_per_gpu} --chdir={case.scratch_path} "
        f"{case.scratch_path}/microhh run test"
    ]


_ITOT, _JTOT, _KTOT = 4, 3, 2


def _make_restart_case(
    tmp_path: Path, itemsize: int = 4, iotimeprec: Optional[int] = None
) -> init.Case:
    """Create a case with two scalars and a restart field u at 60 s."""
    case_directory = tmp_path / "test.restart"
    case_directory.mkdir()

    lines = [
        "[grid]",
        f"itot={_ITOT}",
        f"jtot={_JTOT}",
        f"ktot={_KTOT}",
        "",
        "[fields]",
        "slist=a,b",
        "",
        "[time]",
        "starttime=60",
        "endtime=120",
    ]
    if iotimeprec is not None:
        lines.append(f"iotimeprec={iotimeprec}")
    (case_directory / "test.ini").write_text("\n".join([*lines, ""]))

    case = init.read_case(case_directory)
    timestr = pre.get_restart_time_str(case, 60)
    (case_directory / f"u.{timestr}").write_bytes(
        b"\x01" * (_ITOT * _JTOT * _KTOT * itemsize)
    )
    return case


@pytest.mark.parametrize("itemsize", [4, 8])
def test_zero_restart_fields_are_written_for_all_scalars(
    tmp_path: Path, itemsize: int
) -> None:
    case = _make_restart_case(tmp_path, itemsize=itemsize)

    written = pre.write_zero_restart_fields(case, 60)

    names = ["a.0000060", "a_gradbot.0000060", "b.0000060", "b_gradbot.0000060"]
    assert written == [case.directory / name for name in names]
    for path in written:
        count = _ITOT * _JTOT * (1 if "_gradbot" in path.name else _KTOT)
        assert path.stat().st_size == count * itemsize
        data = np.fromfile(path, dtype=np.float32 if itemsize == 4 else np.float64)
        assert np.all(data == 0)


def test_existing_scalar_is_skipped_by_default(tmp_path: Path) -> None:
    case = _make_restart_case(tmp_path)
    # The restart of scalar a is a symbolic link into another case
    other = tmp_path / "a.0000060"
    other.write_bytes(b"\x02" * (_ITOT * _JTOT * _KTOT * 4))
    (case.directory / "a.0000060").symlink_to(other)

    written = pre.write_zero_restart_fields(case, 60)

    assert [path.name for path in written] == ["b.0000060", "b_gradbot.0000060"]
    assert other.read_bytes() == b"\x02" * (_ITOT * _JTOT * _KTOT * 4)


def test_requested_existing_scalar_raises(tmp_path: Path) -> None:
    case = _make_restart_case(tmp_path)
    (case.directory / "a_gradbot.0000060").write_bytes(b"\x02")

    with pytest.raises(FileExistsError, match="a_gradbot"):
        pre.write_zero_restart_fields(case, 60, scalars=["a", "b"])

    # Nothing is written when one target exists
    assert not (case.directory / "b.0000060").exists()
    assert (case.directory / "a_gradbot.0000060").read_bytes() == b"\x02"


def test_unknown_scalar_raises(tmp_path: Path) -> None:
    case = _make_restart_case(tmp_path)

    with pytest.raises(ValueError, match="not in \\[fields\\] slist"):
        pre.write_zero_restart_fields(case, 60, scalars=["c"])


def test_missing_reference_field_raises(tmp_path: Path) -> None:
    case = _make_restart_case(tmp_path)

    with pytest.raises(FileNotFoundError, match=r"u\.0000120"):
        pre.write_zero_restart_fields(case, 120)


def test_reference_field_of_wrong_size_raises(tmp_path: Path) -> None:
    case = _make_restart_case(tmp_path)
    (case.directory / "u.0000060").write_bytes(b"\x01" * (_ITOT * _JTOT * _KTOT * 2))

    with pytest.raises(ValueError, match="neither single nor double precision"):
        pre.write_zero_restart_fields(case, 60)


def test_zero_restart_fields_use_iotimeprec(tmp_path: Path) -> None:
    # iotimeprec = -1: the file names count tenths of a second
    case = _make_restart_case(tmp_path, iotimeprec=-1)

    written = pre.write_zero_restart_fields(case, 60, scalars=["a"])

    assert [path.name for path in written] == ["a.0000600", "a_gradbot.0000600"]


_BASE_FILES = [
    "grid.0000000",
    "fftwplan.0000000",
    "thermo_basestate.0000000",
    "rhoref.0000000",
]


def _make_parent(tmp_path: Path) -> Path:
    """Create a parent case directory with restart files at 60 s and other output."""
    parent = tmp_path / "parent"
    parent.mkdir()
    names = [
        *_BASE_FILES,
        "u.0000060",
        "th_gradbot.0000060",
        # not restart files: a cross-section at the restart time, a later restart
        "u.xy.00010.0000060",
        "u.0000120",
    ]
    for index, name in enumerate(names):
        (parent / name).write_bytes(bytes([index + 1]) * 8)
    return parent


def _make_restart_preprocessing(tmp_path: Path) -> pre.PreProcessing:
    """Create a pre-processing object for an empty restart case."""
    case = _make_case(tmp_path)
    executable = tmp_path / "microhh"
    executable.write_bytes(b"")
    return pre.PreProcessing(
        case, _make_setup("01:00:00"), microhh_executable_path=executable
    )


_STAGED = sorted([*_BASE_FILES, "th_gradbot.0000060", "u.0000060"])


def test_restart_files_are_linked(tmp_path: Path) -> None:
    parent = _make_parent(tmp_path)
    before = {path.name: path.read_bytes() for path in parent.iterdir()}
    pre_processing = _make_restart_preprocessing(tmp_path)
    directory = Path(pre_processing.case.directory)

    pre_processing.stage_restart_files(parent, "0000060", link=True)

    staged = sorted(path.name for path in directory.iterdir() if path.is_symlink())
    assert staged == _STAGED
    for name in staged:
        link = directory / name
        assert link.readlink() == (parent / name).resolve()
        assert link.read_bytes() == before[name]
    assert {path.name: path.read_bytes() for path in parent.iterdir()} == before


def test_restart_link_targets_the_resolved_file(tmp_path: Path) -> None:
    # The parent is itself a restart whose field u is a link into its own parent
    parent = _make_parent(tmp_path)
    original = tmp_path / "u_original"
    (parent / "u.0000060").rename(original)
    (parent / "u.0000060").symlink_to(original)
    pre_processing = _make_restart_preprocessing(tmp_path)

    pre_processing.stage_restart_files(parent, "0000060", link=True)

    link = Path(pre_processing.case.directory) / "u.0000060"
    assert link.readlink() == original.resolve()


def test_restart_files_are_copied(tmp_path: Path) -> None:
    parent = _make_parent(tmp_path)
    pre_processing = _make_restart_preprocessing(tmp_path)
    directory = Path(pre_processing.case.directory)

    pre_processing.stage_restart_files(parent, "0000060")

    staged = sorted(
        path.name
        for path in directory.iterdir()
        if path.name != "test.ini" and not path.is_symlink()
    )
    assert staged == _STAGED
    for name in staged:
        assert (directory / name).read_bytes() == (parent / name).read_bytes()


@pytest.mark.parametrize("link", [False, True])
def test_existing_restart_files_are_kept(tmp_path: Path, link: bool) -> None:
    parent = _make_parent(tmp_path)
    pre_processing = _make_restart_preprocessing(tmp_path)
    directory = Path(pre_processing.case.directory)
    (directory / "u.0000060").write_bytes(b"\x09")
    # A dangling link must not be followed: copying through it would create
    # the file it points at
    missing = tmp_path / "elsewhere" / "th_gradbot.0000060"
    (directory / "th_gradbot.0000060").symlink_to(missing)

    pre_processing.stage_restart_files(parent, "0000060", link=link)

    assert not (directory / "u.0000060").is_symlink()
    assert (directory / "u.0000060").read_bytes() == b"\x09"
    assert (directory / "th_gradbot.0000060").readlink() == missing
    assert not missing.exists()
    assert (directory / "grid.0000000").exists()


def test_linking_without_restart_raises(tmp_path: Path) -> None:
    pre_processing = _make_restart_preprocessing(tmp_path)
    # validate() checks the remote build over ssh; it is not under test here
    pre_processing._validated = True

    with pytest.raises(ValueError, match="link_restart_files"):
        pre_processing.stage_required_files(link_restart_files=True)


@pytest.mark.parametrize(
    ("switches", "expected"),
    [
        ([], ["ch4"]),
        (["swheat=1"], ["ch4", "me", "te"]),
        (["swmoisture=1"], ["ch4", "me", "qe"]),
        (["swheat=1", "swmoisture=1"], ["ch4", "me", "te", "qe"]),
    ],
)
def test_3d_source_check_requires_microhh_fields(
    tmp_path: Path, switches: list[str], expected: list[str]
) -> None:
    pre_processing = _make_restart_preprocessing(tmp_path)
    directory = Path(pre_processing.case.directory)
    with pre_processing.case.ini_file_path.open("a") as ini:
        ini.write("\n".join(["[source]", "swsource=3d", "sourcelist=ch4", *switches]))
    pre_processing.case.config = Namelist(pre_processing.case.ini_file_path)

    with pytest.raises(FileNotFoundError) as error:
        pre_processing._check_3d_source_files()
    assert str(error.value) == "Missing 3D emission file(s): " + ", ".join(
        f"{name}_emission.0000000" for name in expected
    )

    for name in expected:
        (directory / f"{name}_emission.0000000").touch()
    pre_processing._check_3d_source_files()


def _make_remote_preprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ssh_command: str
) -> pre.PreProcessing:
    """Create a PreProcessing for a remote cluster with an x86-64 executable.

    The shell command `ssh_command` runs instead of ssh, and ``file`` is replaced.
    """
    pre_processing = _make_pre_processing(_make_case(tmp_path))
    pre_processing.alps_setup.ssh_connect = "remote"
    pre_processing.microhh_executable_path = tmp_path / "microhh"
    pre_processing.microhh_executable_path.touch()
    check_output = subprocess.check_output

    def replace_command(
        command: list[str], stderr: int, text: bool = False
    ) -> Union[str, bytes]:
        if command[0] == "file":
            return b"microhh: ELF 64-bit LSB executable, x86-64"
        assert command == ["ssh", "remote", "uname -m"]
        return check_output(["sh", "-c", ssh_command], stderr=stderr, text=text)

    monkeypatch.setattr(subprocess, "check_output", replace_command)
    return pre_processing


def test_remote_architecture_excludes_login_banner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pre_processing = _make_remote_preprocessing(
        tmp_path, monkeypatch, "echo Welcome >&2; echo aarch64"
    )
    assert pre_processing._get_architecture() == "aarch64"


def test_failed_connection_skips_architecture_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pre_processing = _make_remote_preprocessing(
        tmp_path, monkeypatch, "echo Permission denied >&2; exit 255"
    )
    caplog.clear()
    pre_processing._check_microhh_build_architecture()

    messages = [record.getMessage() for record in _warnings(caplog)]
    assert len(messages) == 2
    assert "Failed to connect to remote" in messages[0]
    assert "Permission denied" in messages[0]
    assert "Skipping architecture check" in messages[1]


@pytest.mark.parametrize(
    ("architecture", "expected"),
    [
        ("x86_64", []),
        ("aarch64", ["Mismatch: System is aarch64, but binary is x86_64."]),
    ],
)
def test_executable_is_compared_with_remote_architecture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    architecture: str,
    expected: list[str],
) -> None:
    pre_processing = _make_remote_preprocessing(
        tmp_path, monkeypatch, f"echo {architecture}"
    )
    caplog.clear()
    pre_processing._check_microhh_build_architecture()

    assert [record.getMessage() for record in _warnings(caplog)] == expected
