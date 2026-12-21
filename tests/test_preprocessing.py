"""Tests for the pre-processing helpers."""

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import cscs
import numpy as np
import pytest

import microhh_processing_chain.initialisation as init
from microhh_processing_chain import preprocessing as pre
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
        pre._ensure_wallclock_limit(case, alps_setup)
        # The written value must compare equal to the Slurm run time when the
        # case is set up again.
        pre._ensure_wallclock_limit(case, alps_setup)

    expected = 12000.0 / 3600.0
    assert case.config["master"]["wallclocklimit"] == expected
    on_disk = Namelist(case.ini_file_path)
    assert on_disk["master"]["wallclocklimit"] == expected
    assert on_disk["master"]["npx"] == 1
    assert on_disk["time"]["endtime"] == 3600
    assert not _warnings(caplog)


@pytest.mark.parametrize("existing", ["12", "0.25"])
def test_existing_wallclock_limit_is_replaced_by_slurm_run_time(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, existing: str
) -> None:
    case = _make_case(tmp_path, wallclocklimit=existing)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._ensure_wallclock_limit(case, _make_setup("06:00:00"))

    assert not _warnings(caplog)
    assert case.config["master"]["wallclocklimit"] == 6.0
    assert Namelist(case.ini_file_path)["master"]["wallclocklimit"] == 6.0


def test_short_run_time_sets_wallclock_limit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case = _make_case(tmp_path)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._ensure_wallclock_limit(case, _make_setup("00:30:00"))

    assert case.config["master"]["wallclocklimit"] == 0.5
    assert not _warnings(caplog)


def test_run_time_within_microhh_reserve_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case = _make_case(tmp_path)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._ensure_wallclock_limit(case, _make_setup("00:10:00"))

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "first check" in warnings[0].getMessage()
    assert case.config["master"]["wallclocklimit"] == pytest.approx(1.0 / 6.0)


def test_wallclock_limit_override_is_written(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case = _make_case(tmp_path, wallclocklimit="12")

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._ensure_wallclock_limit(case, _make_setup("06:00:00"), 5.5)

    assert not _warnings(caplog)
    assert Namelist(case.ini_file_path)["master"]["wallclocklimit"] == 5.5


def test_wallclock_limit_override_longer_than_slurm_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case = _make_case(tmp_path)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        pre._ensure_wallclock_limit(case, _make_setup("06:00:00"), 12.0)

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "shorter than 'wallclocklimit'" in warnings[0].getMessage()
    assert case.config["master"]["wallclocklimit"] == 12.0


def test_set_wallclock_limit_overrides_slurm_run_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without __init__, which checks the executable and may connect over SSH.
    pre_processing = pre.PreProcessing.__new__(pre.PreProcessing)
    pre_processing.case = _make_case(tmp_path)
    pre_processing.alps_setup = _make_setup("01:00:00")
    pre_processing._validated = False
    pre_processing._wallclock_limit = None
    # The minimal INI file has no grid; only the wall clock part of validate() runs.
    checks = {name for name in dir(pre.PreProcessing) if name.startswith("_check_")}
    for name in (checks - {"_check_ini_setup_valid"}) | {"_adjust_mpi_settings"}:
        monkeypatch.setattr(pre_processing, name, lambda: None)
    case = pre_processing.case

    pre_processing.set_wallclock_limit(0.75)
    assert case.config.get("master", "wallclocklimit", None) is None
    pre_processing.validate()
    assert case.config["master"]["wallclocklimit"] == 0.75

    # After validation the INI file is updated at once.
    pre_processing.set_wallclock_limit(None)
    assert case.config["master"]["wallclocklimit"] == 1.0

    with pytest.raises(ValueError, match="positive"):
        pre_processing.set_wallclock_limit(0)


def test_3d_source_check_keeps_sourcelist_with_heat(tmp_path: Path) -> None:
    case = _make_case(tmp_path)
    case.modify_ini(
        {"source": {"swsource": "3d", "sourcelist": ["co2", "co"], "swheat": True}}
    )
    for name in ("co2", "co", "te", "qe"):
        (case.directory / f"{name}_emission.0000000").touch()
    # Without __init__, which checks the executable and may connect over SSH.
    pre_processing = pre.PreProcessing.__new__(pre.PreProcessing)
    pre_processing.case = case

    pre_processing._check_3d_source_files()

    # 'te' and 'qe' must not be added to the sourcelist of the case.
    assert case.config["source"]["sourcelist"] == ["co2", "co"]


def _make_gpu_setup() -> cscs.AlpsSetup:
    """Create a single-GPU Alps setup."""
    return cscs.AlpsSetup(
        cluster="santis",
        processor="gpu",
        account="test",
        run_time="10:00:00",
        partition="normal",
        gpus_per_node=1,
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
        assert len(commands) == 2
        assert commands[1] == f"{prefix}{case.scratch_path}/microhh run test"
    else:
        assert commands[1:] == [
            f"{prefix}{jobreport_path} -- {case.scratch_path}/microhh run test",
            f"{jobreport_path} print {case.scratch_path}/jobreport_${{SLURM_JOB_ID}}",
        ]


def test_run_4x_script_with_one_case_runs_in_case_directory(tmp_path: Path) -> None:
    # Regression: with a single case, the sbatch script runs from the shared
    # scratch directory, so MicroHH could not find the case INI file.
    case = _make_case(tmp_path)
    case.scratch_path = tmp_path / "case_dir"
    case.scratch_path.mkdir()

    slurm_job = pre.create_run_4x_script(
        [case], _make_gpu_setup(), scratch_path=tmp_path, mode="restart"
    )

    script = Path(slurm_job.path).read_text().splitlines()
    assert f"#SBATCH --chdir={tmp_path}" in script
    srun_lines = [line for line in script if line.startswith("srun")]
    assert srun_lines == [
        f"srun --chdir={case.scratch_path} {case.scratch_path}/microhh run test"
    ]


# Stands in for srun: records the phase in the case directory and fails with
# status 3 in the directories listed in FAIL_DIRS.
_FAKE_SRUN = """srun() {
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


def _run_multi_commands(
    tmp_path: Path, ncases: int, failing: list[int]
) -> tuple[subprocess.CompletedProcess[str], list[Path]]:
    """Run the commands of a multi-case run with a fake srun in bash."""
    directories = []
    case_list = []
    for index in range(ncases):
        case = init.Case("test", "multi")
        case.directory = tmp_path / f"case{index}"
        case.directory.mkdir()
        directories.append(case.directory)
        case_list.append(case)

    commands = pre._get_multi_run_commands(["init", "run"], case_list)
    script = tmp_path / "run.sh"
    script.write_text(_FAKE_SRUN + "\n".join(commands) + "\n")
    fail_dirs = " ".join(str(directories[index]) for index in failing)
    result = subprocess.run(
        [shutil.which("bash") or "bash", str(script)],
        env={"FAIL_DIRS": fail_dirs, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    return result, directories


def test_multi_run_succeeds_when_all_cases_succeed(tmp_path: Path) -> None:
    result, directories = _run_multi_commands(tmp_path, ncases=4, failing=[])

    assert result.returncode == 0, result.stderr
    for directory in directories:
        assert (directory / "init.started").exists()
        assert (directory / "run.started").exists()


@pytest.mark.parametrize("failing", [[0], [2], [1, 3]])
def test_multi_run_fails_when_one_case_fails(
    tmp_path: Path, failing: list[int]
) -> None:
    # Regression: a bare `wait` returned 0 even when a case had failed, so the
    # job ended as COMPLETED and an `afterok` dependency (e.g. the NetCDF
    # conversion) started on incomplete output.
    result, directories = _run_multi_commands(tmp_path, ncases=4, failing=failing)

    assert result.returncode == 1
    assert "A case failed in the 'init' phase." in result.stderr
    for directory in directories:
        # Every case finishes the failed phase, but no case starts the next.
        assert (directory / "init.started").exists()
        assert not (directory / "run.started").exists()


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
    timestr = pre._restart_time_str(case, 60)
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
