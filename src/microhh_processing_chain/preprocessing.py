"""Pre-processing and job-preparation helpers for MicroHH cases."""

import fnmatch
import logging
import platform
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Optional, Union, cast

import cscs
import ls2d
import numpy as np
import pandas as pd
import xarray as xr

import microhh_processing_chain.initialisation as init
from microhh_processing_chain import (
    compatibility,
    emissions,
    io,
    monitoring,
    utils,
)
from microhh_processing_chain.case_input import ensure_binary_precision
from microhh_processing_chain.enums import RunMode, RunState

logger = logging.getLogger(__name__)

_TWO_DIMENSIONAL_INPUT_FIELDS = frozenset(
    {
        "alb_dif",
        "alb_dir",
        "c_veg",
        "cs_veg",
        "dem",
        "gD",
        "index_veg",
        "lai",
        "lambda_stable",
        "lambda_unstable",
        "rs_soil_min",
        "rs_veg_min",
        "t_bot_water",
        "water_mask",
        "z0h",
        "z0m",
    }
)
_SOIL_INPUT_FIELDS = frozenset({"index_soil", "root_frac", "t_soil", "theta_soil"})

# MicroHH treats the wall clock limit as reached once less than 10 minutes remain
# (hardcoded in Master::at_wall_clock_limit).
_MICROHH_WALLCLOCK_MARGIN = pd.Timedelta(minutes=10)
# Only set wallclocklimit for runs long enough that this reserve costs a small part
# of the run (at most 1/12 at the threshold).
_MIN_RUN_TIME_FOR_WALLCLOCK = pd.Timedelta(hours=2)
# Added to a wall clock limit given by the user for a shorter run, so that MicroHH
# stops 2 minutes before it, enough to write restart files, instead of 10.
_SHORT_RUN_WALLCLOCK_BUFFER = pd.Timedelta(minutes=8)


def _is_switch_active(value: object) -> bool:
    """Return whether a MicroHH configuration switch is active."""
    return bool(value) and value != "0" and value != 0 and str(value).lower() != "false"


def _sync_wallclock_limit(
    case: init.Case,
    alps_setup: cscs.AlpsSetup,
    wallclock_limit: Optional[float] = None,
) -> None:
    """Set ``[master] wallclocklimit`` of a case to the Slurm run time.

    MicroHH writes restart files and stops once less than 10 minutes of
    ``wallclocklimit`` [h] remain. Without the setting, a job that reaches the
    Slurm time limit is killed without writing restart files at that point.

    An existing value is overwritten, so that the limit of an earlier run of the
    same case does not stop a longer one. For Slurm run times shorter than 2 h
    the setting is removed and a warning is logged, because such runs would lose
    a large part of their time to the 10 minute reserve.

    With ``wallclock_limit``, the setting is written for every run time. Below 2 h
    it is written 8 minutes longer, so that MicroHH stops 2 minutes instead of 10
    before ``wallclock_limit``: 0.5 h is written as 38 minutes, and MicroHH stops
    after 28. Its clock starts with the ``run`` phase, so the time spent in the
    ``init`` phase of the same job comes out of these 2 minutes.

    Args:
        case: Case whose INI file is updated if the value changes.
        alps_setup: Slurm setup providing the requested run time.
        wallclock_limit: Time [h] by which MicroHH has to be finished, instead of
            the Slurm run time. A warning is logged if it is longer than the
            Slurm run time.

    Raises:
        ValueError: If ``wallclock_limit`` is 2 minutes or less, for which
            MicroHH would stop at its first check.
    """
    slurm_time = pd.to_timedelta(alps_setup.run_time)
    old_limit = case.config.get("master", "wallclocklimit", None)

    if wallclock_limit is not None:
        limit = pd.Timedelta(hours=wallclock_limit)
        if limit > slurm_time:
            logger.warning(
                "The Slurm run time (%s) is shorter than the wall clock limit "
                "(%g h) of %s. Slurm may kill the job before MicroHH writes "
                "restart files.",
                alps_setup.run_time,
                wallclock_limit,
                case.full_name,
            )
        if limit < _MIN_RUN_TIME_FOR_WALLCLOCK:
            limit += _SHORT_RUN_WALLCLOCK_BUFFER
        if limit <= _MICROHH_WALLCLOCK_MARGIN:
            raise ValueError(
                f"'wallclock_limit' ({wallclock_limit} h) must be longer than "
                f"{_MICROHH_WALLCLOCK_MARGIN - _SHORT_RUN_WALLCLOCK_BUFFER}."
            )
    elif slurm_time < _MIN_RUN_TIME_FOR_WALLCLOCK:
        if old_limit is not None:
            case.modify_ini({"master": {"wallclocklimit": None}})
            logger.info(
                "Removed 'wallclocklimit' (%s h) of %s.", old_limit, case.full_name
            )
        logger.warning(
            "Not using 'wallclocklimit' for %s: the Slurm run time (%s) is "
            "shorter than %s, and MicroHH stops once less than %s of "
            "'wallclocklimit' remain. Slurm will kill the job if it does not "
            "finish in time. Request at least %s if restart files are needed at "
            "the time limit.",
            case.full_name,
            alps_setup.run_time,
            _MIN_RUN_TIME_FOR_WALLCLOCK,
            _MICROHH_WALLCLOCK_MARGIN,
            _MIN_RUN_TIME_FOR_WALLCLOCK,
        )
        return
    else:
        limit = slurm_time

    limit_hours = limit.total_seconds() / 3600.0
    if old_limit == limit_hours:
        return

    case.modify_ini({"master": {"wallclocklimit": limit_hours}})
    logger.info(
        "Setting 'wallclocklimit' of %s to %g h (Slurm run time %s), before: %s.",
        case.full_name,
        limit_hours,
        alps_setup.run_time,
        "not set" if old_limit is None else f"{old_limit} h",
    )


class PreProcessing:
    """Class used for pre-processing and running MicroHH cases.

    Args:
        case:
            :class:`init.Case` to pre-process and run.
        alps_setup:
            Object containing the setup variables used for creating a bash
            script to run the MicroHH simulations.
        microhh_executable_path:
            Path to the MicroHH executable or the directory containing the
            MicroHH executable.
        jobreport_path:
            Path to the GPU job report executable. Only supported on GPU.
        binary_precision:
            Target precision for raw MicroHH binary files.
        microhh_source_path:
            Root of the MicroHH repository the executable was built from.
            :meth:`validate` reads from it which ``.ini`` items the MicroHH
            version of the executable supports. By default, the closest
            parent directory of the executable that is a MicroHH source tree.

    Raises:
        ValueError: If `binary_precision` is not supported, the executable
            cannot be found, or `microhh_source_path` is not a MicroHH source
            tree.
    """

    def __init__(
        self,
        case: init.Case,
        alps_setup: cscs.AlpsSetup,
        microhh_executable_path: Union[str, Path],
        jobreport_path: Optional[Union[str, Path]] = None,
        binary_precision: Optional[type] = None,
        microhh_source_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.case = case
        self.alps_setup = alps_setup
        self._microhh_executable_path = microhh_executable_path
        self.jobreport_path = jobreport_path
        if binary_precision is None:
            self.binary_precision = None
        else:
            try:
                dtype = np.dtype(binary_precision)
            except TypeError as e:
                raise ValueError(
                    "Binary precision must be either np.float32 or np.float64."
                ) from e

            supported_dtypes = {np.dtype(np.float32), np.dtype(np.float64)}
            if dtype not in supported_dtypes:
                raise ValueError(
                    "Binary precision must be either np.float32 or np.float64, "
                    f"not {dtype}."
                )
            self.binary_precision = dtype

        self.microhh_executable_path = self._get_microhh_executable_path()
        self.microhh_source_path = self._get_microhh_source_path(microhh_source_path)
        self._check_microhh_build_architecture()
        self._check_jobpreport_gpu()

        self._validated = False
        self._restart_time: Optional[float] = None

    def _get_microhh_executable_path(self) -> Path:
        """Resolve the MicroHH executable path from a file or containing directory."""
        microhh_executable_path = Path(self._microhh_executable_path)

        if microhh_executable_path.is_file():
            return microhh_executable_path

        mhh_files = list(microhh_executable_path.glob("microhh"))

        if len(mhh_files) != 1:
            raise ValueError(
                "Expected exactly one 'microhh' executable in "
                f"{microhh_executable_path}, but found {len(mhh_files)}."
            )

        return mhh_files[0]

    def _get_microhh_source_path(
        self, microhh_source_path: Optional[Union[str, Path]]
    ) -> Optional[Path]:
        """Resolve the MicroHH source tree, by default from the executable path."""
        if microhh_source_path is None:
            return compatibility.find_source_directory(self.microhh_executable_path)

        if not compatibility.is_source_directory(microhh_source_path):
            raise ValueError(
                f"'microhh_source_path' ({microhh_source_path}) is not the root of "
                "a MicroHH source tree."
            )
        return Path(microhh_source_path)

    def _check_microhh_build_architecture(self) -> None:
        """Check if MicroHH executable matches the system architecture."""
        if not Path(self.microhh_executable_path).exists():
            logger.warning("File %s not found.", self.microhh_executable_path)

        arch = self._get_architecture()

        if arch is None:
            logger.warning(
                "Unable to determine system architecture. Skipping architecture check."
            )
            return

        result = subprocess.check_output(
            ["file", self.microhh_executable_path], stderr=subprocess.STDOUT
        ).decode()
        result_lower = result.lower()

        if "aarch64" in result_lower:
            exec_arch = "aarch64"
        elif "x86-64" in result_lower:
            exec_arch = "x86_64"
        else:
            exec_arch = "unknown"

        if arch != exec_arch:
            logger.error("Mismatch: System is %s, but binary is %s.", arch, exec_arch)

    def _get_architecture(self) -> Optional[str]:
        """Get the architecture of the system.

        If ssh_connect is provided, get the architecture of the remote system.

        Returns:
            Architecture of the system (e.g., 'x86_64', 'aarch64'), or None if the
            connection to the remote system fails.
        """
        if self.alps_setup.ssh_connect:
            try:
                # A login banner goes to stderr and is not part of the architecture.
                return subprocess.check_output(
                    ["ssh", self.alps_setup.ssh_connect, "uname -m"],
                    stderr=subprocess.PIPE,
                    text=True,  # Python 3.7+
                ).strip()
            except subprocess.CalledProcessError as e:
                logger.warning(
                    "Failed to connect to %s. SSH error:\n%s",
                    self.alps_setup.ssh_connect,
                    e.stderr.strip(),
                )
                return None
        else:
            return str(platform.machine())

    def _check_jobpreport_gpu(self) -> None:
        """Check if GPU jobreport is only provided when using GPU partition."""
        if (
            self.alps_setup.processor != cscs.Processor.GPU
            and self.jobreport_path is not None
        ):
            raise ValueError(
                "GPU jobreport is only supported when using GPU partition."
            )

    def validate(
        self,
        restart_time: Optional[float] = None,
        wallclock_limit: Optional[float] = None,
    ) -> None:
        """Validate the case configuration before preparing run files.

        Args:
            restart_time: Time in seconds from which a restart simulation begins.
                When provided, it must match the start time in the INI file.
            wallclock_limit: Time [h] by which MicroHH has to be finished, instead
                of the Slurm run time of the Alps setup.

        Notes:
            Validation preserves the existing GPU setup behavior and may normalize
            ``npx`` and ``npy`` in the INI file when MPI is disabled. It must run
            before :meth:`stage_required_files` and :meth:`create_run_script`,
            because both rely on the normalized INI file.

            ``[master] wallclocklimit`` is set to the Slurm run time of the Alps
            setup if it is at least 2 h, so that MicroHH writes restart files
            and stops before the job is killed. For shorter run times it is
            removed and a warning is logged. An existing value is overwritten.
            ``wallclock_limit`` sets it for every run time; below 2 h, 8 minutes
            are added, so that MicroHH stops 2 minutes before the given time
            instead of 10.

            The INI file is checked against the MicroHH version of the
            executable, read from the MicroHH source code at the commit the
            executable was built from. Items that version does not read and
            switch values it does not support raise a ``ValueError``. They
            only log a warning if the source code cannot be matched exactly,
            as for an executable built with uncommitted changes. The check is
            skipped with a warning if no MicroHH source tree is found.
        """
        if restart_time is not None:
            self._check_restart_ini_updated(restart_time)

        self._check_ini_setup_valid(wallclock_limit)
        self._validated = True

    def stage_required_files(
        self,
        restart_case: Optional[init.Case] = None,
        restart_time: Optional[int] = None,
        link_restart_files: bool = False,
    ) -> None:
        """Stage and verify the files required to run the simulation.

        The MicroHH executable is always copied. The restart files of a restart
        simulation are copied or, with ``link_restart_files``, symbolically
        linked (see :meth:`stage_restart_files`).

        Args:
            restart_case: :class:`init.Case` from which restart files are staged.
            restart_time: Time in seconds identifying the restart files to stage.
            link_restart_files: Link the restart files instead of copying them.
                The links point into ``restart_case``, which must stay in place
                until the simulation has read them at its start.

        Raises:
            RuntimeError: If :meth:`validate` has not been called yet.
            ValueError: If only one restart argument is provided, or if
                ``link_restart_files`` is set without a restart.
            FileNotFoundError: If a required core case file is missing after staging.
        """
        self._require_validation("stage_required_files")

        has_restart_case = restart_case is not None
        has_restart_time = restart_time is not None
        if has_restart_case != has_restart_time:
            raise ValueError(
                "'restart_case' and 'restart_time' must either both be provided "
                "or both be omitted."
            )
        if link_restart_files and not has_restart_case:
            raise ValueError(
                "'link_restart_files' needs 'restart_case' and 'restart_time'."
            )

        self._copy_executable()

        if restart_case is not None and restart_time is not None:
            restart_str = self.get_restart_str(restart_time)
            self.stage_restart_files(
                origin=restart_case.directory,
                timestr=restart_str,
                link=link_restart_files,
            )
            # Remember the restart so that `create_run_script` skips the "init"
            # phase, which would overwrite the restart fields just staged.
            self._restart_time = restart_time

        self._check_required_files()

        if self.binary_precision is not None:
            self._ensure_input_file_precision()

    def _check_required_files(self) -> None:
        """Check if all required files are present in the scratch directory."""
        files_required = [
            f"{self.case.name}_input.nc",
            f"{self.case.name}.ini",
            "microhh",
        ]

        for filename in files_required:
            file_path = Path(self.case.scratch_path, filename)
            if not file_path.exists():
                raise FileNotFoundError(
                    f"Required file '{filename}' not found in "
                    f"'{self.case.scratch_path}'."
                )

    def _ensure_input_file_precision(self) -> None:
        """Convert recognized MicroHH binary inputs to configured precision.

        Each recognized filename is assigned its exact MicroHH field shape.
        Timestep-suffixed files that are not known inputs are left untouched.

        Raises:
            ValueError: If a recognized file has an invalid size, a soil input
                is present without a ``[land_surface]`` configuration, or an
                emission input has no valid ``[source] ktot`` value.
            RuntimeError: If binary precision has not been configured.
        """
        dtype = self.binary_precision
        if dtype is None:
            raise RuntimeError("Binary precision has not been configured.")

        case_directory = Path(self.case.directory)
        itot = self.case.config.grid.itot
        jtot = self.case.config.grid.jtot

        binary_files = sorted(
            file
            for file in case_directory.iterdir()
            if file.is_file() and len(file.suffix) == 8 and file.suffix[1:].isdigit()
        )

        for file in binary_files:
            field_name = file.stem
            if field_name in _TWO_DIMENSIONAL_INPUT_FIELDS or field_name.endswith(
                ("_bot_in", "_sbot")
            ):
                shape = (jtot, itot)
            elif field_name in _SOIL_INPUT_FIELDS:
                if "land_surface" not in self.case.config.groups:
                    raise ValueError(
                        f"Cannot determine the shape of soil input {file}: "
                        "the configuration has no [land_surface] group."
                    )
                shape = (self.case.config.land_surface.ktot, jtot, itot)
            elif field_name.endswith("_emission"):
                emission_ktot = self.case.config.get("source", "ktot", None)
                if isinstance(emission_ktot, bool) or not isinstance(
                    emission_ktot, (int, np.integer)
                ):
                    raise ValueError(
                        f"Cannot determine the shape of emission input {file}: "
                        "[source] ktot must be a positive integer."
                    )
                if emission_ktot <= 0:
                    raise ValueError(
                        f"Cannot determine the shape of emission input {file}: "
                        "[source] ktot must be a positive integer."
                    )
                shape = (int(emission_ktot), jtot, itot)
            else:
                logger.warning(
                    "Skipping precision conversion for unrecognized MicroHH "
                    "binary file %s.",
                    file,
                )
                continue

            ensure_binary_precision(file, shape, dtype.type)

    def get_restart_time(self, target: Optional[float] = None) -> float:
        """Return the latest restart time [s] available in the case directory.

        MicroHH writes ``time.<time>`` before the fields, so a job killed while
        saving leaves an incomplete restart. A time counts only if ``u``, ``v``,
        ``w`` and every prognostic scalar of the setup (the thermodynamic
        scalars, ``sgstke`` of the Deardorff scheme and ``[fields] slist``) have
        a file of the size of the grid, all in the same precision.

        Args:
            target: Latest restart time to consider [s]. By default, all restart
                times are considered.

        Raises:
            FileNotFoundError: If there is no complete restart, or none at or
                before ``target``.
        """
        directory = Path(self.case.directory)
        iotimeprec = self.case.config.get("time", "iotimeprec", 0) or 0

        restart_times = []
        for path in directory.glob("time.*"):
            timestr = path.suffix[1:]
            if not timestr.isdigit():
                continue
            # Rounded to compare equal to the start time in the INI file
            time = round(int(timestr) * 10.0**iotimeprec, 9)
            if target is not None and time > target:
                continue
            problem = self._find_restart_problem(timestr)
            if problem is not None:
                logger.warning(
                    "Skipping the incomplete restart at %g s of %s: %s.",
                    time,
                    self.case.full_name,
                    problem,
                )
                continue
            restart_times.append(time)

        if not restart_times:
            limit = "" if target is None else f" at or before {target} s"
            raise FileNotFoundError(f"No complete restart{limit} in {directory}.")
        return max(restart_times)

    def _find_restart_problem(self, timestr: str) -> Optional[str]:
        """Describe what the restart fields of one time lack, or return None.

        Args:
            timestr: 7-digit time string of the restart files.

        Returns:
            The fields without a file, or the fields whose file does not have
            the size of the grid in single or double precision. None if the
            restart is complete.
        """
        directory = Path(self.case.directory)
        scalars = sorted(self.case._prognostic_scalar_names())
        files = {
            name: directory / f"{name}.{timestr}" for name in ("u", "v", "w", *scalars)
        }
        missing = [name for name, path in files.items() if not path.is_file()]
        if missing:
            return f"no file of {', '.join(missing)}"

        grid = self.case.config["grid"]
        cells = int(grid["itot"]) * int(grid["jtot"]) * int(grid["ktot"])
        sizes = {name: path.stat().st_size for name, path in files.items()}
        # A job killed while saving leaves a short file.
        wrong = [
            name for name, size in sizes.items() if size not in (4 * cells, 8 * cells)
        ]
        if wrong:
            return (
                f"the file of {', '.join(wrong)} does not have the size of the "
                f"grid ({cells} cells)"
            )
        if len(set(sizes.values())) > 1:
            return "the fields are not all in the same precision"
        return None

    def prepare_continuation(
        self,
        end_time: Optional[float] = None,
        wallclock_limit: Optional[float] = None,
        quiet_time: float = 600.0,
    ) -> float:
        """Set a stopped run up to continue from its latest complete restart.

        Sets ``[time] starttime`` to the latest complete restart in the case
        directory (:meth:`get_restart_time`) and ``[time] endtime`` to
        ``end_time``, then validates the case. The case counts as a restart
        afterwards, so :meth:`create_run_script` uses :data:`RunMode.RERUN` and
        the fields are not initialised again. No file is copied or removed:
        MicroHH writes the output after the restart time again.

        Args:
            end_time: End time of the continued run [s]. By default, the end
                time in the INI file is kept.
            wallclock_limit: Wall clock limit [h], see :meth:`validate`.
            quiet_time: Time without a new log line after which the run counts
                as stopped [s], see :func:`monitoring.get_run_state`.

        Returns:
            The restart time [s] from which the run continues.

        Raises:
            RuntimeError: If the run is still running.
            FileNotFoundError: If the case directory has no complete restart.
            ValueError: If the latest complete restart is not before the end
                time, so that nothing is left to run.
        """
        if monitoring.get_run_state(self.case, quiet_time) is RunState.RUNNING:
            raise RuntimeError(
                f"{self.case.full_name} is running: its log was written within "
                f"the last {quiet_time:g} s."
            )

        restart_time = self.get_restart_time()
        if end_time is None:
            end_time = float(self.case.config["time"]["endtime"])
        if restart_time >= end_time:
            raise ValueError(
                f"The latest complete restart of {self.case.full_name} "
                f"({restart_time:g} s) is not before the end time ({end_time:g} s)."
            )

        # Whole seconds stay integers in the INI file.
        start_time = int(restart_time) if restart_time.is_integer() else restart_time
        self.case.modify_ini({"time": {"starttime": start_time, "endtime": end_time}})
        self.validate(restart_time=start_time, wallclock_limit=wallclock_limit)
        self._restart_time = restart_time
        return restart_time

    def _check_restart_ini_updated(self, restart_time: float) -> None:
        """Check if the .ini file has been updated for a restart simulation.

        Args:
            restart_time:
                Time in seconds from which the simulation is restarted.
        """
        start_time = self.case.config["time"]["starttime"]

        if start_time != restart_time:
            raise ValueError(
                f"start time ({start_time}s) in .ini file does not match "
                f"the specified restart_time ({restart_time}s)."
            )
        end_time = self.case.config["time"]["endtime"]
        if end_time <= restart_time:
            raise ValueError(
                f"end time ({end_time}s) must be larger than "
                f"restart_time ({restart_time}s)."
            )

    def start_simulation(self, wait: bool = False) -> None:
        """Start the MicroHH simulation by executing the bash script on CSCS Alps.

        Args:
            wait:
                Specify if the next job should only be submitted
                after the previous one has stopped.
        """
        if self._skip_debug_submission():
            self.case.job_id = None
            return

        self.case.job_id = self.slurm_job.start(wait=wait)

    def _skip_debug_submission(self) -> bool:
        """Return whether a submission should be skipped for debug queue protection."""
        if self.alps_setup.partition_key != "debug":
            return False

        running_jobs = cscs.jobs_in_queue()
        jobs_in_debug_queue = False

        # check if any other job is running in the debug queue
        if not running_jobs.empty:
            jobs_in_debug_queue = not running_jobs[
                running_jobs["PARTITION"] == "debug"
            ].empty

        if not jobs_in_debug_queue:
            return False

        logger.warning(
            "There are other jobs in the queue. "
            "No new job will be started in the debug partition."
        )
        return True

    def cancel_simulation(self) -> None:
        """Cancel the running MicroHH simulation."""
        # check if self has attribute "job_id"
        if not hasattr(self, "job_id"):
            logger.info("Case has not been submitted yet.")

        if self.case.job_id is not None:
            subprocess.run(["scancel", str(self.case.job_id)])
            logger.info("Cancelling simulation %s", self.case.job_id)

    def create_run_script(
        self, overwrite: bool = False, mode: Optional[Union[RunMode, str]] = None
    ) -> cscs.SlurmJob:
        """Create a bash script to run the MicroHH simulation.

        Args:
            overwrite: Whether to overwrite an existing sbatch script.
            mode: Run mode passed to MicroHH. When omitted, the mode follows the
                preparation: :data:`RunMode.RERUN` if :meth:`stage_required_files`
                staged restart files, :data:`RunMode.RUN` otherwise. :data:`RunMode.RUN`
                runs the ``init`` phase, which rewrites the restart fields, so a
                restart simulation must not use it.

        Raises:
            RuntimeError: If :meth:`validate` has not been called yet.
        """
        self._require_validation("create_run_script")

        if mode is None:
            mode = RunMode.RUN if self._restart_time is None else RunMode.RERUN

        job_file = Path(self.case.scratch_path, "run_microhh.sbatch")

        commands = _get_microhh_run_commands(
            case_list=[self.case],
            mode=mode,
            cpus_per_task_per_case=_cpus_per_case(self.alps_setup),
            jobreport_path=(
                str(self.jobreport_path) if self.jobreport_path is not None else None
            ),
        )

        if not job_file.exists() or overwrite:
            self.slurm_job = self.alps_setup.create_sbatch_script(
                commands=commands,
                job_name="run_microhh",
                file_path=job_file,
                scratch_path=self.case.scratch_path,
            )
        else:
            logger.info("Reading existing sbatch script %s", job_file)
            self.slurm_job = cscs.SlurmJob(
                job_file,
                ssh_connect=self.alps_setup.ssh_connect,
            )

        return self.slurm_job

    def _require_validation(self, method_name: str) -> None:
        """Raise if :meth:`validate` has not run before `method_name`.

        Validation normalizes ``npx``/``npy`` in the INI file for GPU runs, so
        copying files or writing an sbatch script beforehand would use stale
        MPI settings.
        """
        if not self._validated:
            raise RuntimeError(
                f"'{method_name}' requires a validated case. Call 'validate()' first."
            )

    def _check_ini_setup_valid(self, wallclock_limit: Optional[float] = None) -> None:
        """Check if the .ini file setup is valid.

        Validates based on the Alps setup and the parameters specified in the .ini file.

        Args:
            wallclock_limit: Wall clock limit [h], see :meth:`validate`.
        """
        self._check_ini_content()
        self._adjust_mpi_settings()
        _sync_wallclock_limit(self.case, self.alps_setup, wallclock_limit)
        self._check_ini_compatibility()
        self._check_grid_match()
        self._check_nodes_match()
        self._check_grid_order()
        self._check_dump()
        self._check_thermo()
        self._check_forcing()
        self._check_boundary_logic()
        self._check_forcing_logic()
        self._check_thermo_logic()
        self._check_source_setup()
        self._check_buffer_height()
        self._check_surface_roughness_height()
        self._check_sample_times()
        self._check_initial_conditions_times()

    def _check_ini_content(self) -> None:
        """Check if the .ini file is not empty."""
        if len(self.case.config.groups) == 0:
            raise ValueError(f"{self.case.name}.ini is empty.")

    def _check_ini_compatibility(self) -> None:
        """Check the .ini file against the MicroHH version of the executable.

        MicroHH ignores items it does not read and aborts on unknown switch
        values, so both are found here, before the job is submitted.

        Raises:
            ValueError: If the .ini file has items or switch values the MicroHH
                version does not support, and the source code read is exactly
                the one the executable was built from.
        """
        if self.microhh_source_path is None:
            logger.warning(
                "No MicroHH source tree found for %s. Skipping the check of "
                "%s.ini against the MicroHH version. Set 'microhh_source_path' "
                "to enable it.",
                self.microhh_executable_path,
                self.case.name,
            )
            return

        version = compatibility.read_executable_version(self.microhh_executable_path)
        schema = compatibility.read_ini_schema(
            self.microhh_source_path, version, self.microhh_executable_path
        )
        problems = compatibility.find_ini_problems(self.case.config, schema)
        version_name = "of unknown version" if version is None else version

        if len(problems) == 0:
            logger.info(
                "%s.ini is compatible with MicroHH %s (%s).",
                self.case.name,
                version_name,
                schema.source,
            )
            return

        message = (
            f"{self.case.name}.ini is not compatible with MicroHH {version_name} "
            f"({self.microhh_executable_path}), checked against the "
            f"{schema.source}:\n" + "\n".join(f"  {problem}" for problem in problems)
        )
        if schema.exact:
            raise ValueError(message)
        logger.warning(
            "%s\nThe source code may differ from the one the executable was "
            "built from, so this is not raised as an error.",
            message,
        )

    def _adjust_mpi_settings(self) -> None:
        """Adjust MPI settings if MPI is disabled."""
        if (
            self.alps_setup.processor == cscs.Processor.GPU
            and self.case.config["master"]["npx"] != 1
            and self.case.config["master"]["npy"] != 1
        ):
            for dim in ["x", "y"]:
                self.case.config.set_value(group="master", variable=f"np{dim}", value=1)
            self.case.config.save(self.case.ini_file_path, allow_overwrite=True)
            logger.info("Overwriting 'npx' and 'npy' because MPI is disabled.")

    def _check_grid_match(self) -> None:
        """Check if the grid size matches the number of processes."""
        itot, jtot, ktot = (
            self.case.config["grid"]["itot"],
            self.case.config["grid"]["jtot"],
            self.case.config["grid"]["ktot"],
        )
        npx, npy = (
            self.case.config["master"]["npx"],
            self.case.config["master"]["npy"],
        )

        if itot % npx != 0:
            raise ValueError(f"itot ({itot}) is not divisible by npx ({npx})")
        if itot % npy != 0:
            raise ValueError(f"itot ({itot}) is not divisible by npy ({npy})")
        if jtot % npx != 0:
            raise ValueError(f"jtot ({jtot}) is not divisible by npx ({npx})")
        if jtot % npy != 0:
            raise ValueError(f"jtot ({jtot}) is not divisible by npy ({npy})")
        if ktot % npx != 0:
            raise ValueError(f"ktot ({ktot}) is not divisible by npx ({npx})")

    def _check_nodes_match(self) -> None:
        """Check if the number of nodes matches the expected value."""
        if self.alps_setup.cluster == "eiger":
            expected_cores = (
                self.case.config["master"]["npx"] * self.case.config["master"]["npy"]
            )
            if self.alps_setup.ntasks_per_node is None:
                raise ValueError(
                    "Alps setup requires 'ntasks_per_node' to validate nodes."
                )

            requested_cores = self.alps_setup.ntasks_per_node * self.alps_setup.nodes
            if expected_cores != requested_cores:
                raise ValueError(
                    f"Requested cores ({requested_cores}) does not match the "
                    f"expected cores ({expected_cores})."
                )

    def _check_grid_order(self) -> None:
        """Check that the grid order matches the orders of the advection schemes."""
        swspatial = self.case.config.get("grid", "swspatialorder", None)
        swpres = self.case.config.get("pres", "swpres", None)
        swadvec = str(self.case.config.get("advec", "swadvec", None))

        if swspatial is None:
            return

        if swpres is not None and int(swpres) != int(swspatial):
            raise ValueError(
                "Grid order 'swspatialorder' "
                f"({swspatial}) does not match pressure advection order "
                f"'swpres' ({swpres})."
            )

        if swadvec is not None and int(swadvec[0]) != int(swspatial):
            raise ValueError(
                f"Grid order 'swspatialorder' ({swspatial}) does not match "
                f"scalar advection order 'swadvec' ({swadvec})."
            )

    def _check_thermo(self) -> None:
        """Check if the thermo settings are valid."""
        swthermo = self.case.config.get("thermo", "swthermo", None)
        swbasestate = self.case.config.get("thermo", "swbasestate", None)
        thref0 = self.case.config.get("thermo", "thref0", None)

        if swbasestate is None:
            return

        if swbasestate == "boussinesq":
            if swthermo == "dry" and thref0 is None:
                raise ValueError(
                    "'thref0' must be specified when using "
                    "'swbasestate'='boussinesq' and 'swthermo'='dry'."
                )

        elif swbasestate == "anelastic":
            swspatial = self.case.config.get("grid", "swspatialorder", None)
            if swspatial == 4:
                raise ValueError(
                    "'swbasestate'='anelastic' is not supported for 'swspatialorder'=4"
                )
        else:
            raise ValueError(
                f"Invalid value for 'swbasestate': {swbasestate}. "
                "Valid options are 'boussinesq' or 'anelastic'."
            )

    def _check_forcing(self) -> None:
        """Check if the specified forcing is valid."""
        force = self.case.config.get("force", "swlspres", None)
        fc = self.case.config.get("force", "fc", None)
        dpdx = self.case.config.get("force", "dpdx", None)

        if force is None or force == 0:
            return
        if force == "geo":
            if fc is None or fc == 0:
                raise ValueError(
                    "Coriolis parameter 'fc' must be specified and non-zero "
                    "when using 'swlspres = geo' forcing."
                )
        elif force == "dpdx":
            dpdx = self.case.config["force"].get("dpdx", None)
            if dpdx is None:
                raise ValueError(
                    "'dpdx' must be specified when using 'swlspres = dpdx' forcing."
                )
        elif force == "uflux":
            uflux = self.case.config["force"].get("uflux", None)
            if uflux is None:
                raise ValueError(
                    "'uflux' must be specified when using 'swlspres = uflux' forcing."
                )
        else:
            raise ValueError(
                f"Invalid value for 'swlspres': {force}. "
                "Valid options are 'geo', 'dpdx', or 'uflux'."
            )

    def _check_alignment(
        self,
        group: str,
        key: str,
        default: Union[str, bool],
        var_pattern: str,
        nc_group: str = "init",
        required_by_list: str = "",
    ) -> bool:
        """Check that active switches have matching variables in a NetCDF group."""
        switch_val = self.case.config.get(group, key, default)

        is_active = _is_switch_active(switch_val)

        available_vars = self._get_vars_in_group(nc_group)
        matching_vars = [v for v in available_vars if fnmatch.fnmatch(v, var_pattern)]
        has_vars = len(matching_vars) > 0

        if is_active and not has_vars:
            raise ValueError(
                f"Switch [{group}] {key} is active, but no variables matching "
                f"'{var_pattern}' found in NetCDF group '{nc_group}'."
            )
        if not is_active and has_vars:
            logger.warning(
                "Switch [%s] %s is not active, but variables matching "
                "'%s' were found in NetCDF group '%s'.",
                group,
                key,
                var_pattern,
                nc_group,
            )
        if not is_active:
            return False

        # Check if items in a list (like timedeplist) exist as variables in ic
        if required_by_list:
            config_list = self.case.config.get(group, required_by_list, [])
            config_list = utils.object_to_list(config_list)
            if len(config_list) == 0:
                raise ValueError(
                    f"Switch [{group}] {key} is active, but the required list "
                    f"[{group}] {required_by_list} is empty."
                )
            for item in config_list:
                item_pattern = var_pattern.replace("*", item).replace("?", item)
                if not any(fnmatch.fnmatch(v, item_pattern) for v in available_vars):
                    raise ValueError(
                        f"Variable '{item}' in [{group}] {required_by_list} "
                        f"not found as '{item_pattern}' in group '{nc_group}'."
                    )

        return is_active

    def _get_vars_in_group(self, group_name: str) -> list[str]:
        """Get variable names from a specific NetCDF group."""
        try:
            initial_cond = xr.open_dataset(
                Path(self.case.directory, f"{self.case.name}_input.nc"),
                group=group_name,
            )
            return [str(v) for v in initial_cond.variables]
        except Exception:
            return []

    def _check_cross(self) -> None:
        """Check that enabled cross-section output has a configured variable list."""
        swcross = self.case.config.get("cross", "swcross", False)
        crosslist = self.case.config.get("cross", "crosslist", []) or []
        if swcross and len(crosslist) == 0:
            raise ValueError("swcross is True, but crosslist is empty.")

    def _check_dump(self) -> None:
        """Check that enabled dump output has a configured variable list."""
        swdump = self.case.config.get("dump", "swdump", False)
        swdumplist = self.case.config.get("dump", "dumplist", []) or []
        if swdump and len(swdumplist) == 0:
            raise ValueError("swdump is True, but dumplist is empty.")

    def _check_forcing_logic(self) -> None:
        """Check consistency between forcing switches and initial-condition groups."""
        # 1. Large Scale Forcing
        swls = self.case.config.get("force", "swls", False)
        swtdep_ls = self.case.config.get("force", "swtimedep_ls", False)

        if swtdep_ls and not swls:
            raise ValueError(
                "swtimedep_ls is True, but swls is False. "
                "swls must be enabled for LS forcing."
            )

        if swls:
            if swtdep_ls:
                self._check_alignment(
                    "force", "swtimedep_ls", False, "*_ls", "timedep", "timedeplist_ls"
                )
            else:
                self._check_alignment("force", "swls", False, "*_ls", "init", "lslist")

        # 2. Geostrophic Forcing
        swlspres = self.case.config.get("force", "swlspres", False)
        swtdep_geo = self.case.config.get("force", "swtimedep_geo", False)

        if swtdep_geo and swlspres != "geo":
            raise ValueError("swtimedep_geo is True, but swlspres is not 'geo'.")

        if swlspres == "geo":
            nc_grp = "timedep" if swtdep_geo else "init"
            self._check_alignment("force", "swlspres", False, "u_geo", nc_grp)
            self._check_alignment("force", "swlspres", False, "v_geo", nc_grp)

        # 3. Subsidence (w_ls)
        swwls = self.case.config.get("force", "swwls", False)
        swtdep_wls = self.case.config.get("force", "swtimedep_wls", False)

        if swtdep_wls and not swwls:
            raise ValueError("swtimedep_wls is True, but swwls is disabled.")

        if swwls:
            nc_grp = "timedep" if swtdep_wls else "init"
            self._check_alignment("force", "swwls", False, "w_ls", nc_grp)

        # 4. Nudging
        swnudge = self.case.config.get("force", "swnudge", False)
        swtdep_nudge = self.case.config.get("force", "swtimedep_nudge", False)

        if swtdep_nudge and not swnudge:
            raise ValueError("swtimedep_nudge is True, but swnudge is False.")

        # nudgefac is always required in 'init' group if nudging is on
        self._check_alignment("force", "swnudge", False, "nudgefac", "init")
        if swtdep_nudge:
            self._check_alignment(
                "force",
                "swtimedep_nudge",
                False,
                "*_nudge",
                "timedep",
                "timedeplist_nudge",
            )
        else:
            self._check_alignment(
                "force", "swnudge", False, "*_nudge", "init", "nudgelist"
            )

    def _check_boundary_logic(self) -> None:
        """Check consistency between boundary switches and timedep input variables."""
        # Requires time_surface and *_sbot in timedep group
        self._check_alignment("boundary", "swtimedep", False, "time_surface", "timedep")
        self._check_alignment(
            "boundary", "swtimedep", False, "*", "timedep", "timedeplist"
        )

    def _check_thermo_logic(self) -> None:
        """Check consistency between thermo switches and timedep input variables."""
        self._check_alignment("thermo", "swtimedep_pbot", False, "p_sbot", "timedep")

    def _check_grid_logic(self) -> None:
        """Check spatial-order consistency."""
        spatial = self.case.config.get("grid", "swspatialorder", None)
        if spatial is None:
            return

        # Check Pressure and Advection match Spatial order
        for grp, key in [("pres", "swpres"), ("advec", "swadvec")]:
            val = str(self.case.config.get(grp, key, spatial))
            # Extract first digit for advection schemes like '2i5'
            if int(val[0]) != int(spatial):
                raise ValueError(
                    f"[{grp}] {key} ({val}) must match [grid] "
                    f"swspatialorder ({spatial})."
                )

    def _check_source_setup(self) -> None:
        """Validate inputs for the configured source implementation."""
        if "source" not in self.case.config.groups:
            return

        if self.case.config.get("source", "swsource", "0") == "3d":
            self._check_3d_source_list()
            self._check_3d_source_files()
            return

        self._check_source_position()
        self._check_source_height()
        self._check_source_sigma()
        self._check_source_list()
        self._check_tdep_source_location()
        self._check_tdep_source_strength()

    def _check_3d_source_list(self) -> None:
        """Check that the sourcelist of 3D sources holds only scalars.

        MicroHH reads the emitted mass flux ``me``, temperature ``te`` and
        humidity ``qe`` with ``swheat`` and ``swmoisture``. It looks up every
        name of the sourcelist as a scalar and stops if there is none.

        Raises:
            ValueError: If ``me``, ``te`` or ``qe`` is in the sourcelist.
        """
        source_names = utils.object_to_list(
            self.case.config.get("source", "sourcelist", [])
        )
        reserved = [name for name in ("me", "te", "qe") if name in source_names]
        if reserved:
            raise ValueError(
                f"{reserved} must not be in the [source] sourcelist of 3D sources. "
                "Use the 'swheat' and 'swmoisture' switches instead."
            )

    def _check_3d_source_files(self) -> None:
        """Check that all required 3D emission files are present."""
        # Copied, because the names added below must not end up in the INI file
        source_names = list(
            utils.object_to_list(self.case.config.get("source", "sourcelist", []))
        )
        # source_3d.cxx reads the emitted mass flux "me" for both switches, the
        # emission temperature "te" with swheat and humidity "qe" with swmoisture.
        swheat = _is_switch_active(self.case.config.get("source", "swheat", False))
        swmoisture = _is_switch_active(
            self.case.config.get("source", "swmoisture", False)
        )
        if swheat or swmoisture:
            source_names.append("me")
        if swheat:
            source_names.append("te")
        if swmoisture:
            source_names.append("qe")
        source_names = list(dict.fromkeys(source_names))

        if _is_switch_active(self.case.config.get("source", "swtimedep", False)):
            loadtime = self.case.config.get("source", "loadtime", None)
            if (
                isinstance(loadtime, bool)
                or not isinstance(loadtime, (int, np.integer))
                or loadtime <= 0
            ):
                raise ValueError(
                    "[source] loadtime must be a positive integer for "
                    "time-dependent 3D sources."
                )

            loadtime = int(loadtime)
            starttime = self.case.config["time"]["starttime"]
            endtime = self.case.config["time"]["endtime"]
            first_time = int(starttime // loadtime) * loadtime
            last_time = int(np.ceil(endtime / loadtime)) * loadtime
            emission_times = range(first_time, last_time + 1, loadtime)
        else:
            emission_times = (0,)

        iotimeprec = self.case.config.get("time", "iotimeprec", 0) or 0
        io_time_factor = 10**iotimeprec
        expected_files = [
            f"{source_name}_emission.{int(time / io_time_factor):07d}"
            for source_name in source_names
            for time in emission_times
        ]
        case_directory = Path(self.case.directory)
        missing_files = [
            filename
            for filename in expected_files
            if not (case_directory / filename).is_file()
        ]
        if missing_files:
            raise FileNotFoundError(
                "Missing 3D emission file(s): " + ", ".join(missing_files)
            )

    def _check_source_position(self) -> None:
        """Check if the source position conflicts with the domain size."""
        for coord in ["x", "y", "z"]:
            source_0 = np.atleast_1d(self.case.config["source"][f"source_{coord}0"])
            sigma = np.atleast_1d(self.case.config["source"][f"sigma_{coord}"])

            if len(source_0) != len(sigma):
                raise ValueError(
                    f"source_{coord}0 and sigma_{coord} must have the same length."
                )

            grid_size = float(self.case.config["grid"][f"{coord}size"])

            for s0, sig in zip(source_0, sigma):
                source_ext = s0 + 2 * sig
                if source_ext > grid_size:
                    raise ValueError(
                        f"{coord}-positioning conflicts with the domain size."
                    )

    def _check_source_height(self) -> None:
        """Check if source height is greater than vertical resolution."""
        source_heights = np.atleast_1d(self.case.config["source"]["source_z0"])
        lowest_grid_level = self._get_lowest_grid_level()

        for source_height in source_heights:
            if source_height < lowest_grid_level:
                logger.info(
                    "Source height of %sm is smaller than the lowest grid level of %sm",
                    source_height,
                    lowest_grid_level,
                )

    def _check_source_sigma(self) -> None:
        """Check if the source std is valid.

        It must be >0 and between grid size/4 and grid size/2 since the source is
        simulated within 4*sigma.
        """
        # check if sigma is zero
        for coord in ["x", "y", "z"]:
            sigmas = np.atleast_1d(self.case.config["source"][f"sigma_{coord}"])
            if np.any(sigmas <= 0):
                raise ValueError(f"'sigma_{coord}' cannot be <=0.")

    def _check_source_list(self) -> None:
        """Check if all required variables have the same length."""
        sourcelist = np.atleast_1d(self.case.config["source"]["sourcelist"])
        source_x0 = np.atleast_1d(self.case.config["source"]["source_x0"])
        source_y0 = np.atleast_1d(self.case.config["source"]["source_y0"])
        source_z0 = np.atleast_1d(self.case.config["source"]["source_z0"])
        sigma_x = np.atleast_1d(self.case.config["source"]["sigma_x"])
        sigma_y = np.atleast_1d(self.case.config["source"]["sigma_y"])
        sigma_z = np.atleast_1d(self.case.config["source"]["sigma_z"])
        strength = np.atleast_1d(self.case.config["source"]["strength"])
        swvmr = np.atleast_1d(self.case.config["source"]["swvmr"])

        if not (
            len(sourcelist)
            == len(source_x0)
            == len(source_y0)
            == len(source_z0)
            == len(sigma_x)
            == len(sigma_y)
            == len(sigma_z)
            == len(strength)
            == len(swvmr)
        ):
            raise ValueError("All source variables must have the same length.")

    def _check_tdep_source_location(self) -> None:
        """Check if switches for source location and initial conditions align."""
        self._check_alignment(
            group="source",
            key="swtimedep_location",
            default=False,
            var_pattern="source_?0_*",
            nc_group="timedep",
        )

    def _check_tdep_source_strength(self) -> None:
        """Check if switches for source strength and initial conditions align."""
        self._check_alignment(
            group="source",
            key="swtimedep_strength",
            default=False,
            var_pattern="source_strength_*",
            nc_group="timedep",
        )

    def _check_buffer_height(self) -> None:
        """Check if the buffer height lies within the domain."""
        if "buffer" not in self.case.config.groups:
            return

        zstart = self.case.config.get("buffer", "zstart", 0)
        zsize = self.case.config.get("grid", "zsize")
        if zsize is None:
            return
        if zstart > zsize:
            raise ValueError(
                f"Buffer height={zstart} lies outside of the domain "
                f" with zsize={zsize}."
            )

    def _check_surface_roughness_height(self) -> None:
        """Check if surface roughness is smaller than the lowest vertical grid level."""
        # read in {case}_input.nc file:
        lowest_grid_level = self._get_lowest_grid_level()
        warning_threshold = 0.9 * lowest_grid_level

        if "boundary" not in self.case.config.groups:
            return

        for roughness_type in ["z0m", "z0h"]:
            if roughness_type in self.case.config["boundary"]:
                surface_roughness = self.case.config["boundary"][roughness_type]
                if surface_roughness >= lowest_grid_level:
                    logger.warning(
                        "Surface roughness (%s = %s m) is larger than the lowest "
                        "level of the grid (=%s m). This will result in NaNs in "
                        "the output or cause the model to crash.",
                        roughness_type,
                        surface_roughness,
                        lowest_grid_level,
                    )
                elif surface_roughness >= warning_threshold:
                    logger.warning(
                        "Surface roughness (%s = %s m) similar to the lowest grid "
                        "level (=%s m). This will result in NaNs in the output or "
                        "cause the model to crash.",
                        roughness_type,
                        surface_roughness,
                        lowest_grid_level,
                    )

    def _check_sample_times(self) -> None:
        """Warn when 2D, 3D, and statistics outputs use different sample times."""
        sample_time_2d = self.case.config.get("cross", "sampletime", None)
        sample_time_3d = self.case.config.get("dump", "sampletime", None)
        sample_time_stats = self.case.config.get("stats", "sampletime", None)

        # Remove None values
        sample_times = [sample_time_3d, sample_time_2d, sample_time_stats]
        sample_times = [s for s in sample_times if s is not None]

        # If more than one unique value exists among the found keys, warn the user
        if len(set(sample_times)) > 1:
            logger.warning(
                "Sample times are not the same. It is recommended to have the same "
                "sample time for 3d output '%.0f's, 2d output '%.0f's, and "
                "statistics '%.0f's for postprocessing convenience.",
                sample_time_3d,
                sample_time_2d,
                sample_time_stats,
            )

    def _check_initial_conditions_times(self) -> None:
        """Check if the times in boundary conditions match config.

        Check if the times specified in the boundary conditions match the time
        specified in the .ini file.
        """
        ic = io.open_initial_cond(self.case)
        if "/timedep" not in ic.groups:
            return

        timedep = ic["/timedep"].dataset

        time_coords = [name for name in timedep.coords if "time" in str(name)]

        for time_coord in time_coords:
            ic_start_time = int(timedep[time_coord].values[0])
            ic_end_time = int(timedep[time_coord].values[-1])

            ini_start_time = int(self.case.config["time"]["starttime"])
            ini_end_time = int(self.case.config["time"]["endtime"])

            # If times do not match exactly, log a general warning.
            if ini_start_time != ic_start_time or ini_end_time != ic_end_time:
                logger.warning(
                    "Times in .ini file do not match exactly the times in initial "
                    "conditions variable '%s': ini start=%ss, ic start=%ss; "
                    "ini end=%ss, ic end=%ss.",
                    time_coord,
                    ini_start_time,
                    ic_start_time,
                    ini_end_time,
                    ic_end_time,
                )

            # Raise value errors for problematic mismatches
            if ini_start_time < ic_start_time:
                raise ValueError(
                    f"Start time in .ini file ({ini_start_time}s) is earlier "
                    f"than the start time in initial conditions variable "
                    f"'{time_coord}' ({ic_start_time}s)."
                )
            if ini_end_time > ic_end_time:
                raise ValueError(
                    f"End time in .ini file ({ini_end_time}s) is later "
                    f"than the end time in initial conditions variable "
                    f"'{time_coord}' ({ic_end_time}s)."
                )

    def _get_lowest_grid_level(self) -> float:
        """Get the lowest atmospheric grid level from the {case}_input.nc file."""
        initial_cond = io.open_initial_cond(self.case)
        grid_values = cast(xr.DataArray, initial_cond["/z"]).values
        non_neg_grid_values = [value for value in grid_values if value >= 0]
        lowest_grid_level = min(non_neg_grid_values)
        return lowest_grid_level

    def _copy_executable(self) -> None:
        """Copy MicroHH executable to scratch."""
        shutil.copy(self.microhh_executable_path, self.case.scratch_path)

    def stage_restart_files(
        self, origin: Union[str, Path], timestr: str, link: bool = False
    ) -> None:
        """Copy or symbolically link MicroHH restart files into the case directory.

        Staged are the time-independent base files (grid, FFTW plan, base state,
        reference density) and every restart field ``<field>.<timestr>`` of
        ``origin``. Cross-sections and other outputs that end in the same time
        string (``u.xy.00010.<timestr>``) are not restart files and are left out.
        The .ini and input.nc files are already copied when creating the case
        using :func:`init.initialise_case`.

        Linking saves the copy of the full 3D fields. MicroHH only reads the
        restart files at its start: it never saves at the first iteration and
        creates every output file exclusively, so a run cannot write through a
        link into ``origin``. The links are absolute and point at the resolved
        file, also when ``origin`` holds links itself.

        A file or link that exists in the case directory already, including a
        dangling link, is kept and not written through.

        Args:
            origin: Case directory of the simulation that wrote the restart files.
            timestr: 7-digit time string of the restart files, see
                :meth:`get_restart_str`.
            link: Link the files instead of copying them.
        """
        origin = Path(origin)

        restart_files = [
            origin / name
            for name in (
                "grid.0000000",
                "fftwplan.0000000",
                "thermo_basestate.0000000",
                "rhoref.0000000",
            )
            if (origin / name).is_file()
        ]
        restart_files += sorted(
            file
            for file in origin.glob(f"*.{timestr}")
            if file.is_file() and file.name.count(".") == 1
        )

        for file in restart_files:
            target_file = Path(self.case.scratch_path, file.name)
            # exists() is False for a dangling link, which a copy would follow
            if target_file.exists() or target_file.is_symlink():
                logger.info(
                    "Restart file %s already exists in the case directory. "
                    "Skipping it.",
                    target_file,
                )
            elif link:
                target_file.symlink_to(file.resolve())
            else:
                shutil.copy(file, target_file)

    def create_3d_emission(
        self,
        tracers: Sequence[str],
        x0: Sequence[float],
        y0: Sequence[float],
        z0: Sequence[float],
        strengths: Union[xr.Dataset, Sequence[float]],
        sigma_x: Optional[Sequence[float]] = None,
        sigma_y: Optional[Sequence[float]] = None,
        sigma_z: Optional[Sequence[float]] = None,
        loadtime: Optional[int] = None,
        overwrite: bool = False,
        cells: Optional[Sequence[Sequence[int]]] = None,
    ) -> None:
        """Write 3D emission fields of tracer sources and switch to them.

        Writes the fields in the configured binary precision with
        :func:`emissions.create_3d_emission` and updates the ``[source]`` group
        of the ``.ini`` file to ``swsource=3d``. Needs the ``case_input.nc``
        file, as the emission is normalised with its base-state density.

        Args:
            tracers: Tracer emitted by each source, e.g. ``["ch4"]``.
            x0: x-position of each source in the LES frame [m].
            y0: y-position of each source in the LES frame [m].
            z0: Height of each source [m].
            strengths: Constant emission of each source [kg s-1], or a
                dataset from :func:`sources.create_strength_profiles` with
                ``to_unit="kg/s"``.
            sigma_x: Width of each Gaussian blob in x [m], sqrt(2) times its
                standard deviation. Without sigmas every source emits into a box
                of grid cells.
            sigma_y: Width of each Gaussian blob in y [m], sqrt(2) times its
                standard deviation.
            sigma_z: Width of each Gaussian blob in z [m], sqrt(2) times its
                standard deviation.
            loadtime: Interval between time-dependent emission fields [s].
            overwrite: Replace existing emission files of the tracers.
            cells: Number of cells in x, y and z of each source without sigmas,
                e.g. ``[(2, 2, 3)]``. By default, one cell.
        """
        dtype = (
            np.float64 if self.binary_precision is None else self.binary_precision.type
        )
        settings = emissions.create_3d_emission(
            self.case,
            tracers=tracers,
            x0=x0,
            y0=y0,
            z0=z0,
            strengths=strengths,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            sigma_z=sigma_z,
            loadtime=loadtime,
            dtype=dtype,
            overwrite=overwrite,
            cells=cells,
        )
        self.case.modify_ini(settings)

    def get_restart_str(self, endtime: int) -> str:
        """Get endtime string used for restart files."""
        return get_restart_time_str(self.case, endtime)


def get_restart_time_str(case: init.Case, time: float) -> str:
    """Return the 7-digit time string of MicroHH restart file names.

    Args:
        case: Case whose ``[time] iotimeprec`` sets the time unit of the string.
        time: Model time [s].
    """
    iotimeprec = case.config.get("time", "iotimeprec", 0) or 0
    return f"{round(time * 10 ** (-iotimeprec)):07d}"


def write_zero_restart_fields(
    case: init.Case,
    restart_time: float,
    scalars: Optional[Sequence[str]] = None,
) -> list[Path]:
    """Write zero-valued restart fields for scalars that a restart lacks.

    At a restart, MicroHH loads every scalar of ``[fields] slist`` from
    ``<name>.<time>`` (``Fields::load``) and, for a scalar with a flux bottom
    boundary condition, its surface gradient from ``<name>_gradbot.<time>``
    (``Boundary_surface::load``). It stops with "Error loading fields" when a
    file is missing or shorter than the grid. Scalars that were not part of the
    run that wrote the restart, e.g. passive tracers left out of a spin-up,
    therefore need these files before a run that includes them can restart.

    The files are raw arrays without header, of shape (ktot, jtot, itot) and
    (jtot, itot), in the precision of the restart field ``u.<time>``. They are
    created as sparse files, which read as zeros but occupy no data blocks. The
    ``_gradbot`` file is written for every scalar; MicroHH does not read it for
    other boundary conditions.

    Call this after the restart files have been copied or linked into the case
    directory. Existing files are never overwritten, because a restart file may
    be a symbolic link into another case.

    Args:
        case: Case that restarts at ``restart_time``.
        restart_time: Model time of the restart [s].
        scalars: Scalars to write. By default, every scalar of ``[fields] slist``
            that has no ``<name>.<time>`` file in the case directory.

    Returns:
        Paths of the written files.

    Raises:
        ValueError: If a scalar is not in ``[fields] slist``, or if the size of
            ``u.<time>`` fits neither single nor double precision.
        FileNotFoundError: If ``u.<time>`` is not in the case directory.
        FileExistsError: If a requested scalar already has a restart file.
    """
    directory = Path(case.directory)
    timestr = get_restart_time_str(case, restart_time)
    slist = utils.object_to_list(case.config.get("fields", "slist", []))

    def present(path: Path) -> bool:
        return path.exists() or path.is_symlink()

    if scalars is None:
        names = []
        for name in slist:
            if present(directory / f"{name}.{timestr}"):
                logger.info(
                    "Restart field %s.%s exists, no zero field written.", name, timestr
                )
            else:
                names.append(name)
    else:
        names = list(scalars)
        unknown = [name for name in names if name not in slist]
        if unknown:
            raise ValueError(
                f"Scalars {unknown} are not in [fields] slist of {case.full_name}."
            )

    itot = int(case.config.grid.itot)
    jtot = int(case.config.grid.jtot)
    ktot = int(case.config.grid.ktot)

    # The restart's u field gives the precision of the MicroHH build
    reference = directory / f"u.{timestr}"
    if not reference.is_file():
        raise FileNotFoundError(
            f"{reference} not found. Copy or link the restart files first."
        )
    itemsize, remainder = divmod(reference.stat().st_size, itot * jtot * ktot)
    if remainder or itemsize not in (4, 8):
        raise ValueError(
            f"The size of {reference} ({reference.stat().st_size} bytes) fits "
            f"neither single nor double precision on a {itot} x {jtot} x {ktot} "
            "grid."
        )

    targets = []
    for name in names:
        targets.append((directory / f"{name}.{timestr}", itot * jtot * ktot))
        targets.append((directory / f"{name}_gradbot.{timestr}", itot * jtot))

    existing = [str(path) for path, _ in targets if present(path)]
    if existing:
        raise FileExistsError(f"Restart files exist already: {existing}")

    written = []
    for path, count in targets:
        # Exclusive creation never follows a symbolic link into another case
        with path.open("xb") as file:
            file.truncate(count * itemsize)
        written.append(path)
        logger.info("Wrote zero restart field %s.", path)

    return written


def _cpus_per_case(alps_setup: cscs.AlpsSetup) -> Optional[int]:
    """Return the number of CPU cores each case runs on.

    MicroHH computes the statistics, and part of a time step of a GPU run, on
    the CPU with OpenMP threads. Slurm binds a job step to one core unless
    ``srun`` is given ``--cpus-per-task``.

    Args:
        alps_setup: Slurm setup of the job.

    Returns:
        ``cpus_per_task`` of the setup if it is set, otherwise the cores Slurm
        allocates with each GPU. ``None`` for a setup that defines neither, for
        which ``srun`` gets no ``--cpus-per-task``.
    """
    if alps_setup.cpus_per_task is not None:
        return alps_setup.cpus_per_task
    return alps_setup.cpus_per_gpu


def _get_microhh_run_commands(
    case_list: list[init.Case],
    mode: Union[RunMode, str] = RunMode.RUN,
    cpus_per_task_per_case: Optional[int] = None,
    gpus_per_node: Optional[int] = None,
    jobreport_path: Optional[str] = None,
) -> list[str]:
    """Generate the shell commands to run MicroHH.

    Args:
        case_list: list of cases to run.
        mode: Run mode, determines which phases of MicroHH to execute.
            "run" (default) executes both "init" and "run" phases, while
            "rerun" and "restart" execute only the "run" phase.
        cpus_per_task_per_case: CPUs per srun step, see :func:`_cpus_per_case`.
            Required for more than one case. For one case, ``None`` leaves
            out ``--cpus-per-task``.
        gpus_per_node: GPUs of each node of the job, one case per GPU.
            Required for more than one case.
        jobreport_path: Optional wrapper prefix for the final phase.

    Returns:
        list of shell command strings.

    Raises:
        ValueError: If `mode` is unknown, if `case_list` is empty, or if
            `cpus_per_task_per_case` or `gpus_per_node` is missing for more
            than one case.
    """
    case_list = list(case_list)
    mode_val = mode.value if isinstance(mode, RunMode) else str(mode).lower()

    if mode_val == RunMode.RUN.value:
        phases = ["init", "run"]
    elif mode_val in (RunMode.RERUN.value, RunMode.RESTART.value):
        phases = ["run"]
    else:
        raise ValueError("mode must be either 'run', 'rerun', or 'restart'")

    if not case_list:
        raise ValueError("Expected at least one case, but got none.")

    if len(case_list) == 1:
        return _get_single_run_command(
            phases,
            case=case_list[0],
            jobreport_path=jobreport_path,
            cpus_per_task=cpus_per_task_per_case,
        )

    if cpus_per_task_per_case is None:
        raise ValueError(
            "cpus_per_task_per_case is required to run more than one case."
        )
    if gpus_per_node is None:
        raise ValueError("gpus_per_node is required to run more than one case.")
    return _get_multi_run_commands(
        phases,
        case_list=case_list,
        cpus_per_task_per_case=cpus_per_task_per_case,
        gpus_per_node=gpus_per_node,
        jobreport_path=jobreport_path,
    )


def _get_single_run_command(
    phases: list[str],
    case: init.Case,
    jobreport_path: Optional[str] = None,
    cpus_per_task: Optional[int] = None,
) -> list[str]:
    """Generate srun commands for a single-case run.

    Each srun step runs inside the case directory, because MicroHH opens
    ``{case.name}.ini`` and its input files relative to the working directory,
    and the sbatch script may run from a different (e.g. parent) directory.

    Args:
        phases: list of MicroHH phases to execute (e.g. ["init", "run"]).
        case: The case to run.
        jobreport_path: Optional jobreport wrapper for the run phase. The
            report is printed into the job output after the run.
        cpus_per_task: CPU cores of the srun step. ``None`` leaves out
            ``--cpus-per-task``; Slurm then binds a step with one task to one
            core.

    Returns:
        list of shell command strings.
    """
    commands = []
    srun_prefix = "srun"
    if cpus_per_task is not None:
        srun_prefix += f" --cpus-per-task={cpus_per_task}"
    srun_prefix += f" --chdir={case.scratch_path}"
    executable = f"{case.scratch_path}/microhh"
    last_phase_idx = len(phases) - 1
    for phase_idx, phase in enumerate(phases):
        if jobreport_path and phase_idx == last_phase_idx:
            cmd = f"{srun_prefix} {jobreport_path} -- {executable} {phase} {case.name}"
        else:
            cmd = f"{srun_prefix} {executable} {phase} {case.name}"
        commands.append(cmd)
    if jobreport_path:
        report = f"{case.scratch_path}/jobreport_${{SLURM_JOB_ID}}"
        # The job must end with the status of the run, not of the report, because
        # dependent jobs start on it.
        commands += ["status=$?", f"{jobreport_path} print {report}", "exit $status"]
    return commands


def _get_multi_run_commands(
    phases: list[str],
    case_list: list[init.Case],
    cpus_per_task_per_case: int,
    gpus_per_node: int,
    jobreport_path: Optional[str] = None,
) -> list[str]:
    """Generate commands that run several cases in parallel, one per GPU.

    Case ``i`` runs on GPU ``i % gpus_per_node`` of node ``i // gpus_per_node``
    of the job. Each srun step is pinned to its node with ``--nodelist``,
    because Slurm could otherwise place several steps on the same node and
    leave other nodes idle. The phases of each case run one after another in a
    background shell function, so a case does not wait for the other cases,
    and a failed phase skips the remaining phases of that case only. The script
    exits with a non-zero status if any case failed.

    Args:
        phases: list of MicroHH phases to execute (e.g. ["init", "run"]).
        case_list: Cases to run in parallel, one per GPU.
        cpus_per_task_per_case: CPUs per srun step.
        gpus_per_node: GPUs of each node of the job.
        jobreport_path: Optional wrapper prefix for the final phase.

    Returns:
        list of shell command strings.
    """
    case_name = _get_common_case_name(case_list)
    n_cases = len(case_list)
    executable = "./microhh"

    commands = [
        "# Nodes of the job; case i runs on node i / GPUS_PER_NODE",
        'NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))',
        f"GPUS_PER_NODE={gpus_per_node}",
        "",
        "# Define the cases to run",
        "DIRS=(",
    ]
    commands.extend(f'    "{case.scratch_path}"' for case in case_list)
    commands.extend(
        [
            ")",
            "",
            "# Run all phases of one case on one GPU",
            "run_case() {",
            "    local i=$1",
            '    local dir="${DIRS[$i]}"',
            '    local node="${NODES[$((i / GPUS_PER_NODE))]}"',
            "    local step_args=(--exclusive --nodes=1 --ntasks=1"
            ' --nodelist="$node"'
            f" --cpus-per-task={cpus_per_task_per_case}"
            ' --gres=gpu:1 --chdir="$dir")',
        ]
    )

    last_phase_idx = len(phases) - 1
    for phase_idx, phase in enumerate(phases):
        wrapper = (
            f"{jobreport_path} -- "
            if jobreport_path and phase_idx == last_phase_idx
            else ""
        )
        cmd = (
            f'    srun "${{step_args[@]}}" --output="$dir/{phase}_microhh_%j.out"'
            f" {wrapper}{executable} {phase} {case_name}"
        )
        if phase_idx != last_phase_idx:
            cmd += " || return 1"
        commands.append(cmd)

    commands.extend(
        [
            "}",
            "",
            "# Launch all cases in parallel",
            "PIDS=()",
            f"for i in {{0..{n_cases - 1}}}; do",
            '    run_case "$i" &',
            "    PIDS+=($!)",
            "done",
            "",
            "# Wait for all cases and fail if any of them failed",
            "status=0",
            'for pid in "${PIDS[@]}"; do',
            '    wait "$pid" || status=1',
            "done",
            "exit $status",
        ]
    )

    return commands


def create_multi_run_script(
    cases: list[init.Case],
    alps_setup: cscs.AlpsSetup,
    scratch_path: Union[str, Path],
    mode: Union[RunMode, str] = RunMode.RUN,
    overwrite: bool = False,
    jobreport_path: Optional[str] = None,
    job_name: Optional[str] = None,
    wallclock_limit: Optional[float] = None,
) -> cscs.SlurmJob:
    """Create a SLURM script that runs prepared simulations on GPU nodes.

    The job runs one case per GPU on ``alps_setup.nodes`` nodes with
    ``alps_setup.gpus_per_node`` GPUs each, e.g. 20 cases on 5 nodes with 4
    GPUs. The whole job counts as a single job towards the Slurm job limit.
    All cases must share the same case name.

    ``[master] wallclocklimit`` in the INI file of each case is set to the Slurm
    run time of `alps_setup` if it is at least 2 h. For shorter run times it is
    removed and a warning is logged. An existing value is overwritten, also one
    set with the `wallclock_limit` of :meth:`PreProcessing.validate`.

    Args:
        cases: Prepared cases to run.
        alps_setup: Slurm setup of the job.
        scratch_path: Working directory of the job, where the sbatch script is
            written.
        mode: Run mode passed to MicroHH, see :class:`RunMode`.
        overwrite: Whether to overwrite an existing sbatch script.
        jobreport_path: Optional jobreport wrapper for the last phase.
        job_name: Name of the Slurm job. Defaults to
            ``{mode}_microhh_{number of cases}x``.
        wallclock_limit: Time [h] by which MicroHH has to be finished, instead of
            the Slurm run time, see :meth:`PreProcessing.validate`.

    Returns:
        Job handle of the sbatch script.

    Raises:
        ValueError: If `alps_setup` allocates no GPUs, if there are more cases
            than allocated GPUs, or if `wallclock_limit` is 2 minutes or less.
    """
    ncases = len(cases)
    run_mode = mode.value if isinstance(mode, RunMode) else str(mode).lower()

    # `gpus_per_node` is only set for GPU partitions
    if alps_setup.gpus_per_node is None:
        raise ValueError(
            "alps_setup allocates no GPUs ('gpus_per_node' is not set), but "
            f"create_multi_run_script runs {ncases} cases on GPU nodes. Use a GPU "
            "setup with 'gpus_per_node' set."
        )

    ngpus = alps_setup.nodes * alps_setup.gpus_per_node
    if ncases > ngpus:
        raise ValueError(
            f"{ncases} cases exceed the {ngpus} GPUs allocated in alps_setup "
            f"({alps_setup.nodes} nodes with {alps_setup.gpus_per_node} GPUs each)."
        )
    if ncases < ngpus:
        logger.warning(
            "%d cases use only %d of the %d allocated GPUs.", ncases, ncases, ngpus
        )

    # The shared setup can differ from the one each case was validated with.
    for case in cases:
        _sync_wallclock_limit(case, alps_setup, wallclock_limit)

    master_job_file = Path(scratch_path, f"{run_mode}_microhh_{ncases}x.sbatch")

    commands = _get_microhh_run_commands(
        case_list=cases,
        mode=mode,
        cpus_per_task_per_case=_cpus_per_case(alps_setup),
        gpus_per_node=alps_setup.gpus_per_node,
        jobreport_path=jobreport_path,
    )

    if not master_job_file.exists() or overwrite:
        slurm_job = alps_setup.create_sbatch_script(
            commands=commands,
            job_name=job_name or f"{run_mode}_microhh_{ncases}x",
            file_path=master_job_file,
            scratch_path=scratch_path,
        )
    else:
        logger.info("Reading existing sbatch script %s", master_job_file)
        slurm_job = cscs.SlurmJob(master_job_file, ssh_connect=alps_setup.ssh_connect)

    return slurm_job


def _get_common_case_name(cases: list[init.Case]) -> str:
    """Return the common base case name required for multi-GPU runs."""
    # Check if all cases have the same base name as this is also how the
    # .ini file and initial conditions are called.
    case_names = np.unique([case.name for case in cases])

    if len(case_names) > 1:
        raise ValueError(
            "Cases must have the same case name for the multi-gpu setup to work."
        )

    return str(case_names[0])


def interpolate_to_model_profile(
    grid: Union[
        np.ndarray,
        ls2d.grid.Grid_equidist,
        ls2d.grid.Grid_linear_stretched,
        ls2d.grid.Grid_stretched,
        ls2d.grid.Grid_stretched_manual,
    ],
    variable_value: Union[float, int] = 0.0,
    variable_profile: Optional[Union[list, np.ndarray]] = None,
    input_profile: Optional[Union[list, np.ndarray]] = None,
) -> np.ndarray:
    """Interpolate a vertical profile to the MicroHH model height levels.

    Can also be used to create a constant profile by specifying only
    *variable_value*.

    Args:
        grid: MicroHH grid object (from LS2D) or a height-level array.
        variable_value: Constant value used when *variable_profile* is
            not provided.
        variable_profile: Vertical profile of the variable to
            interpolate.
        input_profile: Height levels corresponding to
            *variable_profile*.

    Returns:
        Values interpolated (or filled) to the model height levels.

    Raises:
        ValueError: If neither *variable_value* nor *variable_profile*
            is provided, or if *grid* is not a recognised type.
    """
    # check if variable value or variable profile is provided
    if variable_value is None and variable_profile is None:
        raise ValueError(
            "Please provide either a variable value or a variable profile."
        )

    if isinstance(grid, np.ndarray):
        model_profile = grid
    elif isinstance(
        grid,
        (
            ls2d.grid.Grid_equidist,
            ls2d.grid.Grid_linear_stretched,
            ls2d.grid.Grid_stretched,
            ls2d.grid.Grid_stretched_manual,
        ),
    ):
        model_profile = grid.z
    else:
        raise TypeError(
            "Provided grid is not valid. Please provide a np.ndarray or ls2d.grid."
        )

    # convert model profile and variable profile to numpy arrays
    if variable_profile is not None:
        variable_profile = np.array(variable_profile)
    if input_profile is not None:
        input_profile = np.array(input_profile)

    if variable_profile is None:
        model_var_profile = np.full(len(model_profile), variable_value)
    else:
        if input_profile is None:
            raise ValueError(
                "Please provide 'input_profile' when 'variable_profile' is given."
            )
        model_var_profile = np.interp(model_profile, input_profile, variable_profile)

    return model_var_profile


__all__ = [
    "PreProcessing",
    "create_multi_run_script",
    "interpolate_to_model_profile",
]
