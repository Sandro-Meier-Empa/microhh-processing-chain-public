"""Tests for the progress and run state read from the MicroHH log."""

import os
from pathlib import Path
from typing import Optional

import pandas as pd
import pytest

import microhh_processing_chain.initialisation as init
from microhh_processing_chain import monitoring
from microhh_processing_chain.enums import RunState

_HEADER = (
    "    ITER          TIME      CPUDT          DT      CFL     DNUM"
    "         DIV              MOM              TKE             MASS\n"
)


def _log_line(iteration: int, time: float) -> str:
    """Return a time step line in the format of MicroHH."""
    return (
        f"{iteration:8d} {time:13.6G} {4.4689:10.4f} {0.6302:11.3E} {1.5:8.4f} "
        f"{0.0838:8.4f} {9.047e-07:11.3E} {0.56067121:16.8E} {0.207664251:16.8E} "
        f"{0.00186966686:16.8E}\n"
    )


def _make_case(
    tmp_path: Path, log: Optional[str] = None, log_age: float = 0.0
) -> init.Case:
    """Create a case that ends at 3600 s, with a log written ``log_age`` s ago."""
    case_directory = tmp_path / "test.state"
    case_directory.mkdir()
    (case_directory / "test.ini").write_text(
        "[time]\nstarttime=0\nendtime=3600\n", encoding="utf-8"
    )
    case = init.read_case(case_directory)
    if log is not None:
        case.out_file_path.write_text(log, encoding="utf-8")
        modified = case.out_file_path.stat().st_mtime - log_age
        os.utime(case.out_file_path, (modified, modified))
    return case


def test_model_time_is_none_without_a_log(tmp_path: Path) -> None:
    assert monitoring.get_model_time(_make_case(tmp_path)) is None


def test_model_time_is_none_before_the_first_time_step(tmp_path: Path) -> None:
    assert monitoring.get_model_time(_make_case(tmp_path, _HEADER)) is None


def test_model_time_is_the_last_time_step(tmp_path: Path) -> None:
    log = _HEADER + _log_line(0, 0.0) + _log_line(5, 2.5) + _log_line(10, 5.25)

    assert monitoring.get_model_time(_make_case(tmp_path, log)) == 5.25


def test_model_time_of_a_long_log_reads_its_end(tmp_path: Path) -> None:
    lines = [_log_line(i, 0.5 * i) for i in range(2000)]
    case = _make_case(tmp_path, _HEADER + "".join(lines))
    assert case.out_file_path.stat().st_size > 50 * monitoring._LOG_TAIL_BYTES

    assert monitoring.get_model_time(case) == 999.5


def test_model_time_skips_the_header_of_a_restart(tmp_path: Path) -> None:
    log = _HEADER + _log_line(0, 0.0) + _log_line(5, 900.0) + _HEADER

    assert monitoring.get_model_time(_make_case(tmp_path, log)) == 900.0


def test_model_time_ignores_a_line_being_written(tmp_path: Path) -> None:
    unfinished = _log_line(10, 1800.0)[:20]
    log = _HEADER + _log_line(5, 900.0) + unfinished

    assert monitoring.get_model_time(_make_case(tmp_path, log)) == 900.0


def test_model_time_is_found_behind_a_long_message(tmp_path: Path) -> None:
    message = "ERROR: the run has failed\n" * 400
    assert len(message) > 2 * monitoring._LOG_TAIL_BYTES
    log = _HEADER + _log_line(5, 900.0) + message

    assert monitoring.get_model_time(_make_case(tmp_path, log)) == 900.0


@pytest.mark.parametrize(
    ("log", "expected"),
    [
        (None, 0.0),
        (_HEADER, 0.0),
        (_HEADER + _log_line(5, 900.0), 900.0),
        (_HEADER + _log_line(5, 900.0) + _log_line(10, 1800.0)[:20], 900.0),
    ],
)
def test_progress_from_out_is_the_model_time_and_the_end_time(
    tmp_path: Path, log: Optional[str], expected: float
) -> None:
    case = _make_case(tmp_path, log)

    assert monitoring.get_simulation_progress_from_out(case) == (expected, 3600)


def test_queue_progress_uses_the_restart_files_before_the_first_time_step(
    tmp_path: Path,
) -> None:
    case = _make_case(tmp_path, _HEADER)
    (case.directory / "time.0001800").touch()
    jobs = pd.DataFrame({"JOBID": ["1"], "WORK_DIR": [str(case.directory)]})

    assert monitoring.add_progress_to_df(jobs)["PROGRESS [%]"].tolist() == [50.0]


def test_run_state_is_built_without_a_log(tmp_path: Path) -> None:
    assert monitoring.get_run_state(_make_case(tmp_path)) is RunState.BUILT


@pytest.mark.parametrize(
    ("log", "log_age", "expected"),
    [
        (_HEADER, 10.0, RunState.RUNNING),
        (_HEADER + _log_line(5, 900.0), 10.0, RunState.RUNNING),
        (_HEADER + _log_line(5, 900.0), 3600.0, RunState.STOPPED),
        (_HEADER, 3600.0, RunState.STOPPED),
        (_HEADER + _log_line(20, 3600.0), 10.0, RunState.FINISHED),
        (_HEADER + _log_line(20, 3600.0), 3600.0, RunState.FINISHED),
    ],
)
def test_run_state_follows_the_log(
    tmp_path: Path, log: str, log_age: float, expected: RunState
) -> None:
    case = _make_case(tmp_path, log, log_age)

    assert monitoring.get_run_state(case) is expected


def test_run_state_takes_the_quiet_time(tmp_path: Path) -> None:
    case = _make_case(tmp_path, _HEADER + _log_line(5, 900.0), log_age=120.0)

    assert monitoring.get_run_state(case, quiet_time=60.0) is RunState.STOPPED
    assert monitoring.get_run_state(case, quiet_time=300.0) is RunState.RUNNING


def test_run_state_compares_the_end_time_as_the_log_prints_it(tmp_path: Path) -> None:
    case = _make_case(tmp_path, _HEADER + _log_line(900, 1234567.4), log_age=3600.0)
    assert monitoring.get_model_time(case) == 1234570.0

    case.modify_ini({"time": {"endtime": 1234567.4}})
    assert monitoring.get_run_state(case) is RunState.FINISHED

    case.modify_ini({"time": {"endtime": 1234580.0}})
    assert monitoring.get_run_state(case) is RunState.STOPPED
