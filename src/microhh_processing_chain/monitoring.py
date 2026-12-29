"""MicroHH simulation monitoring helpers."""

import concurrent.futures
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd

from microhh_processing_chain.constants import PrintColor
from microhh_processing_chain.enums import RunState

if TYPE_CHECKING:
    from microhh_processing_chain.initialisation import Case

_LOG_TAIL_BYTES = 4096


def add_progress_to_df(df: pd.DataFrame) -> pd.DataFrame:
    """Add MicroHH simulation progress to a DataFrame containing queued jobs.

    A job's ``WORK_DIR`` is either a case directory (single-case job) or the
    folder holding the cases of a multi-GPU job (see
    :func:`~microhh_processing_chain.preprocessing.create_multi_run_script`). The
    cases of a multi-GPU job are the subdirectories that contain the job's run
    log ``run_microhh_<JOBID>.out``.

    Args:
        df: DataFrame containing jobs in the queue, with the columns ``JOBID``
            and ``WORK_DIR``.

    Returns:
        Jobs in the queue with two added columns: ``PROGRESS [%]``, the
        progress of the slowest case of each job (``NaN`` for jobs without
        readable MicroHH cases), and ``CASE_PROGRESS [%]``, the progress of
        each case of a multi-case job.
    """
    progress = []
    case_progress = []

    for _, row in df.iterrows():
        # ``squeue -o %all`` has two JOBID columns (equal except for array jobs),
        # so the row lookup can return a Series instead of a scalar
        job_id = row["JOBID"]
        if isinstance(job_id, pd.Series):
            job_id = job_id.iloc[0]
        try:
            cases = _job_cases(Path(str(row["WORK_DIR"])), str(job_id))
            percentages = [_case_progress_percentage(case) for case in cases]
        except Exception:
            percentages = []

        progress.append(round(min(percentages), 1) if percentages else np.nan)
        case_progress.append(
            " / ".join(f"{p:.1f}" for p in percentages) if len(percentages) > 1 else ""
        )

    df["PROGRESS [%]"] = progress
    df["CASE_PROGRESS [%]"] = case_progress

    return df


def _job_cases(job_dir: Path, job_id: str) -> list["Case"]:
    """Return the MicroHH cases run by a Slurm job.

    Args:
        job_dir: Working directory of the job.
        job_id: Slurm job ID.

    Returns:
        The case in *job_dir* for a single-case job, otherwise the cases in the
        subdirectories of *job_dir* that contain ``run_microhh_<job_id>.out``,
        sorted by directory name. Empty if there are neither.
    """
    import microhh_processing_chain.initialisation as init

    try:
        return [init.read_case(job_dir)]
    except FileNotFoundError:
        pass

    case_dirs = sorted(
        log.parent for log in job_dir.glob(f"*/run_microhh_{job_id}.out")
    )
    return [init.read_case(case_dir) for case_dir in case_dirs]


def _case_progress_percentage(case: "Case") -> float:
    """Return the progress of a case in percent of its end time.

    Uses the model time in the MicroHH ``.out`` file, which is updated every
    ``outputiter`` steps, and falls back to the latest restart file while the
    ``.out`` file has no time step yet.
    """
    current, end = get_simulation_progress_from_out(case)
    if current == 0:
        current, end = get_simulation_progress_from_files(case)
    return float(current) / end * 100


def print_simulation_progress(case: "Case") -> None:
    """Print the progress of a MicroHH simulation."""
    current_timestep, max_timestep = get_simulation_progress_from_out(case)
    progress_percentage = current_timestep / max_timestep * 100

    if progress_percentage == 0.0:
        color = PrintColor.RED
    elif progress_percentage == 100.0:
        color = PrintColor.GREEN
    else:
        color = PrintColor.YELLOW

    end_color = PrintColor.ENDC

    print(
        f"{color.value}Simulation progress of {case.full_name}: "
        f"{progress_percentage:.1f}% ({current_timestep}s out of {max_timestep}s)"
        f"{end_color.value}"
    )


def get_simulation_progress_from_files(case: "Case") -> tuple[int, int]:
    """Get current simulation progress from binary MicroHH grid files."""
    current_timestep = 0

    def process_file(file: Path) -> int:
        if file.is_file() and file.name.startswith("time."):
            try:
                return int(file.name[5:])
            except ValueError:
                return 0
        return 0

    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(process_file, file) for file in case.directory.iterdir()
        ]
        for future in concurrent.futures.as_completed(futures):
            timestep = future.result()
            current_timestep = max(current_timestep, timestep)

    max_timestep = int(case.config["time"]["endtime"])

    return current_timestep, max_timestep


def get_simulation_progress_from_out(case: "Case") -> tuple[float, int]:
    """Get current simulation progress from the MicroHH ``.out`` file.

    Args:
        case: Case whose ``.out`` file is read.

    Returns:
        The model time [s] from :func:`get_model_time`, 0 if the log has no time
        step yet, and the end time [s].
    """
    model_time = get_model_time(case)
    current_timestep = 0.0 if model_time is None else model_time
    max_timestep = int(case.config["time"]["endtime"])

    return current_timestep, max_timestep


def get_model_time(case: "Case") -> Optional[float]:
    """Return the model time [s] of the last time step in the MicroHH log.

    Only the end of the ``.out`` file is read, so the cost does not grow with
    the length of the run. A line that MicroHH is still writing is ignored.

    Args:
        case: Case whose ``.out`` file is read.

    Returns:
        The model time [s], or None if there is no ``.out`` file or it holds no
        time step yet.
    """
    path = case.out_file_path
    if not path.exists():
        return None

    size = path.stat().st_size
    tail = _LOG_TAIL_BYTES
    while True:
        start = max(0, size - tail)
        with path.open("rb") as file:
            file.seek(start)
            lines = file.read(size - start).decode(errors="replace").split("\n")
        # The first line is cut off unless the block starts at the start of the
        # file; the last element is the text after the last line break.
        complete = lines[(1 if start > 0 else 0) : -1]
        for line in reversed(complete):
            model_time = _time_of_log_line(line)
            if model_time is not None:
                return model_time
        if start == 0:
            return None
        tail *= 4


def _time_of_log_line(line: str) -> Optional[float]:
    """Return the model time [s] of a time step line of the log, else None."""
    columns = line.split()
    if len(columns) < 2 or not columns[0].isdigit():
        return None
    try:
        return float(columns[1])
    except ValueError:
        return None


def get_run_state(case: "Case", quiet_time: float = 600.0) -> RunState:
    """Return the state of a MicroHH run, judged from its log.

    The state does not need a Slurm job id, so it also holds for cases that
    share one job. It is read from the ``.out`` file alone:

    - ``BUILT``: there is no ``.out`` file; the time loop has not started.
    - ``FINISHED``: the log has reached ``[time] endtime``. The log gives the
      time with 6 significant digits, and the end time is compared at this
      precision.
    - ``RUNNING``: the log was written within the last ``quiet_time``.
    - ``STOPPED``: the log ends before the end time and has been quiet for
      longer. This is a run that hit its wall clock limit, was cancelled or
      failed.

    A run that has just stopped counts as ``RUNNING`` until ``quiet_time`` has
    passed. Choose ``quiet_time`` longer than the wall clock time between two
    log lines (``[time] outputiter`` steps) and the time it takes to save a
    restart.

    Args:
        case: Case to judge.
        quiet_time: Time without a new log line after which a run counts as
            stopped [s].

    Returns:
        The state of the run.
    """
    path = case.out_file_path
    if not path.exists():
        return RunState.BUILT

    model_time = get_model_time(case)
    end_time = float(f"{float(case.config['time']['endtime']):.6G}")
    if model_time is not None and model_time >= end_time:
        return RunState.FINISHED

    age = time.time() - path.stat().st_mtime
    return RunState.RUNNING if age < quiet_time else RunState.STOPPED


def extract_job_id(case: "Case") -> int | None:
    """Extract the Slurm job ID from a MicroHH run output file name."""
    files = case.directory.glob("run_microhh_*.out")
    for file in files:
        match = re.search(r"run_microhh_(\d+)\.out", file.name)
        if match:
            return int(match.group(1))
    return None


__all__ = [
    "add_progress_to_df",
    "extract_job_id",
    "get_model_time",
    "get_run_state",
    "get_simulation_progress_from_files",
    "get_simulation_progress_from_out",
    "print_simulation_progress",
]
