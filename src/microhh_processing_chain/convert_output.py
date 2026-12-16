"""Convert the binary output of one MicroHH case to NetCDF.

Run as ``python -m microhh_processing_chain.convert_output --directory <case>``.
Without further arguments, every time of every 3D dump (``[dump] dumplist``)
and cross-section (``[cross] crosslist``) of the case's .ini file is converted.
With ``--append``, the output of a restarted run is added to the NetCDF files
that exist already. The process exits with status 1 if a file could not be
written, so a Slurm job running it fails.

:func:`microhh_processing_chain.postprocessing.submit_output_conversion` writes
and submits Slurm jobs that run this module.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import microhh_processing_chain.initialisation as init
import microhh_processing_chain.postprocessing as post

logger = logging.getLogger(__name__)


def _variable_list(values: Optional[list[str]]) -> Optional[list[str]]:
    """Return None for the .ini default and an empty list for ``none``."""
    if values is None:
        return None
    if [value.lower() for value in values] == ["none"]:
        return []
    return values


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse the command line arguments.

    Args:
        argv: Arguments without the program name. Defaults to ``sys.argv``.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        prog="python -m microhh_processing_chain.convert_output",
        description="Convert the binary output of a MicroHH case to NetCDF.",
    )
    parser.add_argument(
        "--directory", type=Path, required=True, help="MicroHH case directory."
    )
    parser.add_argument(
        "--vars_3d",
        nargs="+",
        help="3D variables. Defaults to [dump] dumplist; 'none' skips 3D output.",
    )
    parser.add_argument(
        "--vars_2d",
        nargs="+",
        help="Cross-section variables. Defaults to [cross] crosslist; 'none' "
        "skips cross-sections.",
    )
    parser.add_argument(
        "--start_time",
        type=float,
        help="First time to convert [s]. Defaults to [time] starttime.",
    )
    parser.add_argument(
        "--end_time",
        type=float,
        help="Last time to convert [s]. Defaults to [time] endtime.",
    )
    parser.add_argument(
        "--sample_time_3d",
        type=float,
        help="Interval of the 3D output [s]. Defaults to [dump] sampletime.",
    )
    parser.add_argument(
        "--sample_time_2d",
        type=float,
        help="Interval of the cross-sections [s]. Defaults to [cross] sampletime.",
    )
    parser.add_argument(
        "--nprocs", type=int, default=1, help="Number of worker processes."
    )
    parser.add_argument(
        "--output_directory",
        type=Path,
        help="Directory of the NetCDF files. Defaults to the case directory.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--append",
        action="store_true",
        help="Add later times to existing NetCDF files (restart).",
    )
    mode.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing NetCDF files."
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Convert the output of one case.

    Args:
        argv: Arguments without the program name. Defaults to ``sys.argv``.

    Returns:
        0 if every file was written, 1 otherwise.
    """
    args = parse_args(argv)

    logger.info("Processing case: %s", args.directory)
    post_processing = post.PostProcessing(init.read_case(args.directory))

    failed = post_processing.create_3d_output(
        variables=_variable_list(args.vars_3d),
        start_time=args.start_time,
        end_time=args.end_time,
        sample_time=args.sample_time_3d,
        nprocs=args.nprocs,
        overwrite=args.overwrite,
        output_directory=args.output_directory,
        append=args.append,
    )
    failed += post_processing.create_2d_output(
        variables=_variable_list(args.vars_2d),
        start_time=args.start_time,
        end_time=args.end_time,
        sample_time=args.sample_time_2d,
        nprocs=args.nprocs,
        overwrite=args.overwrite,
        output_directory=args.output_directory,
        append=args.append,
    )

    if failed:
        logger.error(
            "Finished case in %s; %d files FAILED: %s",
            args.directory,
            len(failed),
            ", ".join(str(path) for path in failed),
        )
        return 1

    logger.info("Finished case in %s", args.directory)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
