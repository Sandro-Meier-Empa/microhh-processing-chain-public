"""Post-processing utilities for MicroHH model output."""

import filecmp
import logging
import os
import re
import shlex
import shutil
import sys
import zipfile
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Literal, Optional, TypeVar, Union, cast

import cscs
import netCDF4
import numpy as np
import pandas as pd
import pyproj
import ucat
import xarray as xr
from tqdm.auto import tqdm

import microhh_processing_chain.initialisation as init
import microhh_processing_chain.io as io
import microhh_processing_chain.sources as src
import microhh_processing_chain.thermodynamics as thermodynamics
from microhh_processing_chain import binary_output, utils
from microhh_processing_chain.constants import GAS_MOLAR_MASS
from microhh_processing_chain.enums import Precision

logger = logging.getLogger(__name__)

XarrayData = TypeVar("XarrayData", xr.Dataset, xr.DataTree)


def _find_mismatches(source: Path, target: Path) -> list[Path]:
    """Return the paths whose content differs between two files or directories.

    Files are compared byte by byte. Directories are compared recursively: a
    file present on only one side counts as a mismatch.

    Args:
        source: Original file or directory.
        target: Copy of ``source`` to check.

    Returns:
        Sorted paths, relative to ``source`` for directories and the file name
        otherwise, that differ or exist on one side only. Empty if both match.
    """
    if source.is_dir() and target.is_dir():
        source_files = {p.relative_to(source) for p in source.rglob("*") if p.is_file()}
        target_files = {p.relative_to(target) for p in target.rglob("*") if p.is_file()}
        mismatches = source_files ^ target_files
        mismatches.update(
            relative
            for relative in source_files & target_files
            if not filecmp.cmp(source / relative, target / relative, shallow=False)
        )
        return sorted(mismatches)

    if (
        source.is_file()
        and target.is_file()
        and filecmp.cmp(source, target, shallow=False)
    ):
        return []

    return [Path(source.name)]


def convert_microhh_grid_to_coords(
    data: xr.Dataset,
    *,
    anchor_lat: float,
    anchor_lon: float,
    anchor_x: float,
    anchor_y: float,
    projected_crs: Union[str, int, pyproj.CRS] = "EPSG:32632",
) -> xr.Dataset:
    """Georeference a native MicroHH grid from one explicit anchor point.

    The native point ``(anchor_x, anchor_y)`` is translated to the projected
    representation of ``(anchor_lon, anchor_lat)``. The translation is applied
    to every native cell centre without changing the underlying data arrays.

    Args:
        data: Dataset on one-dimensional ``x`` and ``y`` cell-centre
            coordinates.
        anchor_lat: WGS84 latitude of the anchor point.
        anchor_lon: WGS84 longitude of the anchor point.
        anchor_x: Native MicroHH x coordinate of the anchor point.
        anchor_y: Native MicroHH y coordinate of the anchor point.
        projected_crs: Projected metre-based CRS used to place the grid.

    Returns:
        Dataset using ``nrows``/``nobs`` dimensions with two-dimensional
        projected ``x``/``y`` variables and WGS84 ``lon``/``lat`` coordinates.

    Raises:
        TypeError: If an anchor is not a real scalar.
        ValueError: If coordinates, anchors, or the projected CRS are invalid.
    """
    for dimension in ("x", "y"):
        if dimension not in data.dims or dimension not in data.coords:
            raise ValueError(
                f"MicroHH data must have a '{dimension}' dimension coordinate."
            )
        coordinate = data.coords[dimension]
        if coordinate.dims != (dimension,) or coordinate.size == 0:
            raise ValueError(
                f"MicroHH '{dimension}' must be a non-empty one-dimensional coordinate."
            )
        if not np.all(np.isfinite(coordinate.values)):
            raise ValueError(f"MicroHH '{dimension}' coordinates must be finite.")

    anchors = {
        "anchor_lat": anchor_lat,
        "anchor_lon": anchor_lon,
        "anchor_x": anchor_x,
        "anchor_y": anchor_y,
    }
    anchor_values: dict[str, float] = {}
    for name, value in anchors.items():
        try:
            scalar = float(value)
        except (TypeError, ValueError) as error:
            raise TypeError(f"{name} must be a real scalar.") from error
        if not np.isfinite(scalar):
            raise ValueError(f"{name} must be finite.")
        anchor_values[name] = scalar
    if not -90.0 <= anchor_values["anchor_lat"] <= 90.0:
        raise ValueError("anchor_lat must be between -90 and 90 degrees.")
    if not -180.0 <= anchor_values["anchor_lon"] <= 180.0:
        raise ValueError("anchor_lon must be between -180 and 180 degrees.")

    crs = pyproj.CRS.from_user_input(projected_crs)
    if not crs.is_projected:
        raise ValueError("projected_crs must be a projected coordinate system.")
    if len(crs.axis_info) < 2 or any(
        not np.isclose(axis.unit_conversion_factor, 1.0) for axis in crs.axis_info[:2]
    ):
        raise ValueError("projected_crs must use metres on both horizontal axes.")

    to_projected = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    projected_anchor_x, projected_anchor_y = to_projected.transform(
        anchor_values["anchor_lon"], anchor_values["anchor_lat"]
    )
    if not np.isfinite(projected_anchor_x) or not np.isfinite(projected_anchor_y):
        raise ValueError("The anchor cannot be represented in projected_crs.")
    x_values = np.asarray(data.coords["x"].values, dtype=float) + (
        projected_anchor_x - anchor_values["anchor_x"]
    )
    y_values = np.asarray(data.coords["y"].values, dtype=float) + (
        projected_anchor_y - anchor_values["anchor_y"]
    )
    center_x, center_y = np.meshgrid(x_values, y_values, indexing="xy")

    to_geographic = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon_grid, lat_grid = to_geographic.transform(center_x, center_y)

    converted = data.rename({"x": "nobs", "y": "nrows"})
    converted = converted.drop_vars(["nrows", "nobs"], errors="ignore")
    converted = converted.assign_coords(
        lon=(
            ("nrows", "nobs"),
            lon_grid,
            {"units": "degrees_east", "standard_name": "longitude", "epsg": 4326},
        ),
        lat=(
            ("nrows", "nobs"),
            lat_grid,
            {"units": "degrees_north", "standard_name": "latitude", "epsg": 4326},
        ),
    )
    crs_attrs = _coordinate_crs_attrs(crs)
    converted["x"] = (
        ("nrows", "nobs"),
        center_x,
        {"units": "m", **crs_attrs},
    )
    converted["y"] = (
        ("nrows", "nobs"),
        center_y,
        {"units": "m", **crs_attrs},
    )
    return converted


def _coordinate_crs_attrs(crs: pyproj.CRS) -> dict[str, Union[int, str]]:
    """Return a compact CRS identifier for projected coordinate variables."""
    authority = crs.to_authority()
    if authority is not None and authority[0].upper() == "EPSG":
        return {"epsg": int(authority[1])}
    return {"crs": crs.to_string()}


def convert_microhh_timestep_to_date(
    data: XarrayData, start_date: Union[str, pd.Timestamp]
) -> XarrayData:
    """Convert MicroHH model time into UTC timestamps.

    Numeric time coordinates are interpreted as MicroHH model seconds, so
    missing output timesteps remain missing after conversion. For a DataTree,
    such as the statistics file, every node with a ``time`` coordinate is
    converted.

    Args:
        data: Dataset or DataTree with a MicroHH ``time`` coordinate.
        start_date: Model start date in UTC, e.g. ``time.datetime_utc`` from
            the .ini file.

    Returns:
        Data of the input type with ``time`` converted to UTC timestamps.
    """
    start_timestamp = _as_naive_utc_timestamp(start_date)

    if isinstance(data, xr.DataTree):
        return cast(
            XarrayData,
            data.map_over_datasets(lambda ds: _assign_utc_time(ds, start_timestamp)),
        )

    return _assign_utc_time(data, start_timestamp)


def _assign_utc_time(dataset: xr.Dataset, start_timestamp: pd.Timestamp) -> xr.Dataset:
    """Convert ``time`` of a dataset to UTC, leaving datasets without it unchanged."""
    if "time" not in dataset.coords:
        return dataset

    dataset = dataset.assign_coords(
        time=_convert_microhh_time_coord(dataset["time"], start_timestamp)
    )
    dataset["time"].attrs.update({"timezone": "UTC"})
    return dataset


def _as_naive_utc_timestamp(value: Union[str, pd.Timestamp]) -> pd.Timestamp:
    """Parse a timestamp and return it as timezone-naive UTC with ns precision."""
    if isinstance(value, str):
        converted = pd.to_datetime(value)
        if pd.isna(converted):
            raise ValueError(f"Could not parse timestamp: {value}")
        timestamp = pd.Timestamp(converted)
    else:
        timestamp = pd.Timestamp(value)

    if timestamp.tz is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)

    timestamp_ns = timestamp.as_unit("ns")
    if timestamp_ns is pd.NaT:
        raise ValueError(f"Could not parse timestamp: {value}")
    if not isinstance(timestamp_ns, pd.Timestamp):
        raise TypeError(
            f"Expected pandas Timestamp, got {type(timestamp_ns).__name__}."
        )

    return timestamp_ns


def _convert_microhh_time_coord(
    time_coord: xr.DataArray, start_timestamp: pd.Timestamp
) -> pd.DatetimeIndex:
    """Convert a MicroHH time coordinate to datetimes without filling gaps."""
    if np.issubdtype(time_coord.dtype, np.datetime64):
        return _convert_datetime_time_coord(time_coord, start_timestamp)

    if np.issubdtype(time_coord.dtype, np.integer) or np.issubdtype(
        time_coord.dtype, np.floating
    ):
        time_delta = pd.to_timedelta(time_coord.to_numpy(), unit="s")
        return pd.DatetimeIndex(
            pd.DatetimeIndex(start_timestamp + time_delta).astype("datetime64[ns]")
        )

    raise ValueError("Data type of 'time' was not recognized.")


def _convert_datetime_time_coord(
    time_coord: xr.DataArray, start_timestamp: pd.Timestamp
) -> pd.DatetimeIndex:
    """Convert decoded model-time datetimes to timestamps."""
    time_values = pd.DatetimeIndex(pd.to_datetime(time_coord.values))
    if time_values.tz is not None:
        time_values = time_values.tz_convert("UTC").tz_localize(None)
    time_values = pd.DatetimeIndex(time_values.astype("datetime64[ns]"))

    origin = _get_time_origin_from_cf_units(time_coord)
    if origin is None:
        logger.debug(
            "No decodable CF time origin found. Preserving existing datetime values."
        )
        return time_values

    time_delta = time_values - origin
    return pd.DatetimeIndex(
        pd.DatetimeIndex(start_timestamp + time_delta).astype("datetime64[ns]")
    )


def _get_time_origin_from_cf_units(time_coord: xr.DataArray) -> Optional[pd.Timestamp]:
    """Return the origin from a CF-style time units string, if available."""
    units = time_coord.encoding.get("units") or time_coord.attrs.get("units")
    if not isinstance(units, str):
        return None

    match = re.match(r"^\s*\w+\s+since\s+(.+?)\s*$", units)
    if match is None:
        return None

    try:
        return _as_naive_utc_timestamp(match.group(1))
    except (ValueError, TypeError):
        logger.debug("Could not parse time origin from units=%r.", units)
        return None


class PostProcessing:
    """Class used for post-processing MicroHH cases and handling the output.

    Args:
        case:
            :class:`init.Case` to post-process.
    """

    def __init__(self, case: init.Case) -> None:
        self.case = case

    def process_case_on_alps(
        self,
        alps_setup: cscs.AlpsSetup,
        py_file_path: str,
        job_name: str,
        python_path: str,
        additional_args: Optional[dict] = None,
        overwrite: bool = False,
        start_jobs: bool = True,
    ) -> cscs.SlurmJob:
        """Submit a bash script to process a case on alps.

        Make sure that the python venv used for processing was created with the
        same uenv as the one in alps_setup.

        Args:
            alps_setup:
                Alps setup which should be used to process the case.
            py_file_path:
                File to the python script which should be executed to process the case.
            job_name:
                Name of the job. Determines the name of the resulting slurm.out script
                and the job name in the queue.
            python_path:
                Path of the python environment to use.
            additional_args:
                Additional arguments for the function called in the python script.
            overwrite:
                Specify if an existing sbatch script should be overwritten.
            start_jobs:
                Specify if the job should be started.

        Returns:
            Union[str, Path]:
                Path to the created sbatch script.
        """
        if additional_args is None:
            additional_args = {}

        job_name_formatted = job_name.replace(" ", "_").replace("-", "_")

        # create command for bash script
        cmd_parts = [
            # "srun",
            str(python_path),
            str(py_file_path),
            "--directory",
            str(self.case.directory),
        ]

        for key, value in additional_args.items():
            if isinstance(value, list):  # convert list to string for command
                cmd_parts.extend([f"--{key}", *[str(item) for item in value]])
            else:
                cmd_parts.extend([f"--{key}", str(value)])

        cmd = shlex.join(cmd_parts)

        # submit sbatch script to run post processing in parallel on alps
        job_file = Path(self.case.scratch_path, f"{job_name_formatted}.sbatch")

        if job_file.exists() and overwrite:
            job_file.unlink()

        if not job_file.exists() or overwrite:
            slurm_job = alps_setup.create_sbatch_script(
                commands=cmd,
                job_name=job_name_formatted,
                file_path=job_file,
                scratch_path=self.case.scratch_path,
            )
        else:
            logger.info("Reading existing sbatch script %s", job_file)

            slurm_job = cscs.SlurmJob(job_file, ssh_connect=alps_setup.ssh_connect)

        if start_jobs:
            slurm_job.start(wait=False)

        return slurm_job

    def create_3d_output(
        self,
        variables: Optional[Union[str, list]] = None,
        precision: Union[Precision, str] = Precision.SINGLE,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        sample_time: Optional[float] = None,
        nprocs: Optional[int] = None,
        overwrite: bool = False,
        output_directory: Optional[Union[str, Path]] = None,
        append: bool = False,
    ) -> list[Path]:
        """Create 3D netCDF files for the variables specified.

        Args:
            variables:
                Modelled variables which should be processed.
                E.g. ["u", "v", "w", "ch4", "qt", "th"]. Defaults to
                ``[dump] dumplist`` of the .ini file.
            precision:
                :class:`Precision` used for the created .nc file.
            start_time:
                Start time in s of the data to process.
            end_time:
                End time in s of the data to process.
            sample_time:
                Sample time in s of the output .nc file.
            nprocs:
                Number of worker processes for parallel processing.
            overwrite:
                Specify if existing .nc files should be overwritten.
            output_directory:
                Directory of the .nc files. Defaults to the case directory.
            append:
                Add the times later than the last time of an existing .nc file
                to that file, e.g. after a restart.

        Returns:
            .nc files that could not be written.
        """
        variables_list = (
            None if variables is None else np.atleast_1d(variables).tolist()
        )

        if variables_list is not None and not variables_list:
            return []

        return binary_output.convert_3d_fields(
            directory=self.case.directory,
            ini_file=f"{self.case.name}.ini",
            variables=variables_list,
            precision=precision,
            start_time=start_time,
            end_time=end_time,
            sample_time=sample_time,
            nprocs=1 if nprocs is None else nprocs,
            overwrite=overwrite,
            output_directory=output_directory,
            append=append,
        )

    def create_2d_output(
        self,
        variables: Optional[Union[str, list]] = None,
        modes: Optional[list] = None,
        indexes: Optional[list] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        sample_time: Optional[float] = None,
        precision: Union[Precision, str] = Precision.SINGLE,
        nprocs: Optional[int] = None,
        compression: bool = True,
        order: Optional[int] = None,
        overwrite: bool = False,
        output_directory: Optional[Union[str, Path]] = None,
        append: bool = False,
    ) -> list[Path]:
        """Create cross-section netCDF files for the variables specified.

        Args:
            variables:
                Modelled variables which should be processed.
                E.g. ["u", "v", "w", "ch4", "qt", "th"]. Defaults to
                ``[cross] crosslist`` of the .ini file.
            modes:
                Cross-section modes to process. Available options are "xy", "xz", "yz".
                If not provided, modes are determined from the .ini file.
            indexes:
                Indices of the cross-sections to process.
            start_time:
                Start time in s of the data to process.
            end_time:
                End time in s of the data to process.
            sample_time:
                Sample time in s of the cross-section output.
            precision:
                :class:`Precision` used for the created .nc file.
            nprocs:
                Number of worker processes for parallel processing.
            compression:
                Enable compression in the netCDF file.
            order:
                Spatial order used to read the MicroHH grid.
            overwrite:
                Specify if existing files should be overwritten.
            output_directory:
                Directory of the .nc files. Defaults to the case directory.
            append:
                Add the times later than the last time of an existing .nc file
                to that file, e.g. after a restart.

        Returns:
            .nc files that could not be written.
        """
        variables_list = (
            None if variables is None else np.atleast_1d(variables).tolist()
        )
        if variables_list is not None and not variables_list:
            return []

        return binary_output.convert_cross_sections(
            directory=self.case.directory,
            ini_file=f"{self.case.name}.ini",
            variables=variables_list,
            modes=modes,
            indexes=indexes,
            precision=precision,
            start_time=start_time,
            end_time=end_time,
            sample_time=sample_time,
            nprocs=1 if nprocs is None else nprocs,
            compression=compression,
            order=order,
            overwrite=overwrite,
            output_directory=output_directory,
            append=append,
        )

    def archive_case_on_store(
        self,
        store_path: Union[str, Path],
        overwrite: bool = False,
        variables: Optional[Union[str, list]] = None,
    ) -> None:
        """Copy files used for running MicroHH to store for reproducibility.

        Every copied file is checked byte by byte against its original, and so
        is every file that is already on store when ``overwrite`` is False.

        Args:
            store_path:
                Path to the folder where the files should be copied to.
            overwrite:
                Specify if existing files on 'store' should be overwritten.
            variables:
                Names of the processed {var}.nc files to copy.

        Raises:
            FileExistsError: A file already on store differs from the original
                and ``overwrite`` is False.
            OSError: A copy does not match its original.
        """
        store_path = Path(store_path) / self.case.full_name

        # Handle target path
        if not store_path.exists():
            store_path.mkdir(parents=True, exist_ok=True)
        elif overwrite:
            shutil.rmtree(store_path)
            logger.warning("Overwriting %s.", store_path)
            store_path.mkdir(parents=True)

        # Copy files for reproducibility
        file_patterns = [
            "*" + self.case.name + ".ini",
            "*" + self.case.name + "_input.nc",
            "*" + self.case.name + ".out",
            "*" + self.case.name + ".default.*.nc",
            "init_microhh_*.out",
            "run_microhh_*.out",
            "run_microhh.sbatch",
            "microhh",
            "jobreport_*",
            "*_benchmark.json",
        ]
        for pattern in file_patterns:
            self.move_pattern_to_store(
                pattern, store_path=store_path, overwrite=overwrite
            )

        if variables is not None:
            variables_list = np.atleast_1d(variables).tolist()
            for var in variables_list:
                pattern = f"{var}.nc"
                self.move_pattern_to_store(
                    pattern, store_path=store_path, overwrite=overwrite
                )

    def move_pattern_to_store(
        self, pattern: str, store_path: Union[str, Path], overwrite: bool = False
    ) -> None:
        """Copy files or folders with a certain pattern to store.

        Each copy is compared byte by byte with its original. A file or folder
        that already exists on store is skipped if it matches the original.

        Args:
            pattern:
                Pattern of files or folders which should be copied.
            store_path:
                Path to the folder where the files or folders should be copied to.
            overwrite:
                Specify if existing files or folders should be overwritten.

        Raises:
            FileExistsError: A file or folder already on store differs from the
                original and ``overwrite`` is False.
            OSError: A copy does not match its original.
        """
        store_path = Path(store_path)

        for item in self.case.directory.glob(pattern):
            dest_item = store_path / item.name

            if dest_item.exists() and not overwrite:
                mismatches = _find_mismatches(item, dest_item)
                if mismatches:
                    raise FileExistsError(
                        f"'{dest_item}' already exists and differs from '{item}' "
                        f"in: {', '.join(str(path) for path in mismatches)}. "
                        "Pass overwrite=True to replace it."
                    )
                logger.info(
                    "'%s' is already archived in '%s' and matches. Skipping.",
                    item.name,
                    store_path,
                )
                continue

            if dest_item.exists() and overwrite:
                if dest_item.is_dir():
                    shutil.rmtree(dest_item)
                else:
                    dest_item.unlink()

            if item.is_dir():
                shutil.copytree(item, dest_item)
            else:
                shutil.copy(item, dest_item)

            mismatches = _find_mismatches(item, dest_item)
            if mismatches:
                raise OSError(
                    f"Copy '{dest_item}' does not match '{item}' "
                    f"in: {', '.join(str(path) for path in mismatches)}."
                )

            logger.info(
                "Successfully copied and verified '%s' in '%s'.", item.name, store_path
            )

    def zip_binary_files(
        self, file_pattern: str = "^.*", remove_files: bool = False
    ) -> None:
        """Zip all binary files matching the given pattern together.

        Args:
            file_pattern:
                Pattern of files to zip.
            remove_files:
                Specify if the grid files should be removed after zipping them together.
        """
        zip_filename = (
            f"{file_pattern}.zip" if file_pattern != "^.*" else "binary_files.zip"
        )
        zip_file_path = Path(self.case.directory, zip_filename)

        if zip_file_path.exists():
            logger.info("%s already exists. Skipping...", zip_file_path)
            return

        pattern = re.compile(rf"{file_pattern}\.\d{{7}}$")
        matching_files = [
            file for file in self.case.directory.iterdir() if pattern.match(file.name)
        ]

        if not matching_files:
            logger.warning(
                "No files matching the pattern '%s' were found. Skipping...",
                file_pattern,
            )
            return

        with zipfile.ZipFile(zip_file_path, "w") as zip_file:
            for file in tqdm(matching_files, desc="Zipping files", unit="file"):
                zip_file.write(file, file.name)

        logger.info("%d files were zipped to '%s'.", len(matching_files), zip_file_path)

        if remove_files:
            for file in tqdm(matching_files, desc="Removing files", unit="file"):
                file.unlink()

    def unzip_binary_files(self, remove_zip_file: bool = False) -> None:
        """Unzip the binary grid files to scratch."""
        zip_filename = Path(self.case.directory, "binary_grid_files.zip")

        if not zip_filename.exists():
            logger.warning("%s does not exist. Skipping...", zip_filename)
            return

        with zipfile.ZipFile(zip_filename, "r") as zip_ref:
            zip_ref.extractall(self.case.directory)

        logger.info(
            "Files from '%s' successfully extracted to '%s'",
            zip_filename,
            self.case.directory,
        )

        if remove_zip_file:
            zip_filename.unlink()

    def open_3d_prognostic_variable(
        self, variable: str, chunks: Optional[Union[str, dict]] = None
    ) -> xr.Dataset:
        """Open 3D output netCDF file of 'variable' from model output.

        Args:
            variable:
                Variable name of dataset to open.
            chunks:
                Chunks used when processing the netCDF files with xarray.

        Returns:
            3D NetCDF file from model output.
        """
        file_path = Path(self.case.directory, f"{variable.lower()}.nc")

        if not file_path.exists():
            self.create_3d_output(variables=variable.lower())

        data = io.open_microhh_nc(case=self.case, variable=variable, chunks=chunks)
        data = self._nc_assign_names_and_attributes(data)

        return data

    def _nc_assign_names_and_attributes(self, data: xr.Dataset) -> xr.Dataset:
        """Assign long_name and unit attributes to variables in a .nc file.

        FIXME: Check if swvmr is in ini file

        Args:
            data:
                MicroHH dataset to which the attributes and units should be assigned.
        """
        if src.is_3d_source(self.case):
            swvmr = False
        else:
            swvmr = all(self.case.config_bool_list("source", "swvmr"))

        if swvmr:
            unit = "mol mol-1"
            prefix = "volume"
        else:
            unit = "kg kg-1"
            prefix = "mass"

        variables = {
            var: (f"{var} {prefix} mixing ratio", unit) for var in GAS_MOLAR_MASS
        }
        variables.update(
            {
                "th": ("potential temperature", "K"),
                "thl": ("liquid water potential temperature", "K"),
                "qt": ("total water mixing ratio", "kg kg-1"),
                "u": ("zonal wind component", "m s-1"),
                "v": ("meridional wind component", "m s-1"),
                "w": ("vertical wind component", "m s-1"),
                "p": ("air pressure", "Pa"),
            }
        )

        # Assign attributes to variables
        for var in data.variables:
            var_name = str(var).lower()
            if var_name in variables:
                long_name, unit = variables[var_name]
                data[var].attrs.update({"long_name": long_name, "units": unit})

        return data

    def handle_prognostic_variables(
        self,
        variables: Union[str, list],
        filename: str,
        overwrite: bool = False,
        save: bool = True,
        chunks: Optional[dict] = None,
        interpolate: bool = True,
    ) -> xr.Dataset:
        """Combine .nc files of different variables to one file.

        Args:
            variables:
                Modelled variables which should be processed.
                E.g. ["u", "v", "w", "ch4", "qt", "th"]
            filename:
                Name of the file without path or file extension.
            overwrite:
                Indicate if an existing file should be overwritten.
            save:
                Indicate if the created file should be saved.
            chunks:
                Chunks used when processing the netCDF files with xarray.
            interpolate:
                Whether to interpolate the variables to the grid midpoint.

        Returns:
            Dataset with combined variables.
        """
        file_path = Path(self.case.directory, f"{filename}.nc")

        # Check if the output file already exists
        if file_path.exists() and not overwrite:
            # If the file exists, open and return it
            return io.open_microhh_nc(case=self.case, variable=filename, chunks=chunks)

        # combine the prognostic variables into one dataset
        combined_dataset = self.combine_prognostic_variables(
            variables=variables, chunks=chunks, interpolate=interpolate
        )

        # Save the combined dataset to a new NetCDF file
        if save:
            logger.info("Saving %s", file_path)
            combined_dataset.to_netcdf(file_path)

        return combined_dataset

    def combine_prognostic_variables(
        self,
        variables: Union[str, list],
        data: Optional[xr.Dataset] = None,
        chunks: Optional[Union[str, dict]] = None,
        interpolate: bool = True,
    ) -> xr.Dataset:
        """Combine multiple prognostic variables of the MicroHH output.

        Combine the specified variables into one dataset.
        Specify either the variables to combine or give a dataset to
        which the new variables should be added.

        Args:
            variables:
                Variable(s) to add together or to assign to the given dataset.
            data:
                If given, the variable(s) are added to this dataset
            chunks:
                Chunks used when processing the netCDF files with xarray.
            interpolate:
                Whether to interpolate the variables to the grid midpoint.

        Returns:
            Dataset containing the combined variables.
        """
        variables_list = np.atleast_1d(variables).tolist()
        datasets = [] if data is None else [data]

        for var in variables_list:
            dataset = self.open_3d_prognostic_variable(var, chunks=chunks)

            if interpolate:
                # homogenise dimensions
                dataset = self.interpolate_to_grid_midpoint(dataset)
                # dataset = dataset.persist()
            datasets.append(dataset)

        # Merge all datasets into one
        logger.info("Combining datasets...")
        combined_dataset = xr.merge(
            datasets, combine_attrs="no_conflicts", join="outer"
        )

        return combined_dataset

    def interpolate_to_grid_midpoint(self, data: xr.Dataset) -> xr.Dataset:
        """Interpolate variables at grid edges 'h' to the middle of the grid.

        Args:
            data: Dataset with the variables to interpolate.

        Returns:
            Dataset with the interpolated variables.
        """
        dim = self._get_dims_at_grid_boundaries(data)

        if dim is None:
            return data

        new_dim_name = dim[:-1]
        data = data.rename({dim: new_dim_name})

        logger.info("Interpolating %s to %s", dim, new_dim_name)

        if dim == "zh":
            # Use initial conditions since vertical grid can be stretched
            midpoints = io.open_initial_cond(self.case)["/z"]
        else:
            spacing = data[new_dim_name].diff(new_dim_name)
            half = spacing.median(skipna=True) / 2
            midpoints = data[new_dim_name] + half

        data_interpolated = data.interp(
            {new_dim_name: midpoints}, kwargs={"fill_value": "extrapolate"}
        )

        return data_interpolated

    def _get_dims_at_grid_boundaries(self, data: xr.Dataset) -> Optional[str]:
        """Get the name of the dimension at the grid boundaries.

        Args:
            data:
                Dataset which contains a dimension which is sampled at the boundaries
                of the grid.

        Returns:
            str: Name of dimension which is sampled at the grid boundaries.
        """
        # iterate over the dimensions of the Dataset
        for dim in list(data.dims):
            # check if the dimension name ends with 'h'
            dim_name = str(dim)
            if dim_name.endswith("h"):
                return dim_name

        return None

    def create_sources_dataset(
        self,
        lat: Union[list, np.ndarray],
        lon: Union[list, np.ndarray],
        source_names: Optional[Union[list, np.ndarray]] = None,
        source_labels: Optional[Union[list, np.ndarray]] = None,
    ) -> xr.Dataset:
        """Create a sources dataset used for the plume detection and in 'ddeq'.

        Args:
            lat:
                List of latitudes for the locations of a source.
            lon:
                List of longitudes for the locations of a source.
            source_names:
                List of names of the sources. Should not contain any special
                characters. If not specified, the sources will be numbered
                starting with source1 etc.
            source_labels:
                List of names of the sources used for plotting.
                If not specified, the sources will be numbered
                starting with source1 etc.

        Returns:
            Dataset with source information.
        """
        parameters = src.source_parameters(self.case)
        nr_sources = parameters.sizes["source"]

        source_names = (
            source_names
            or source_labels
            or [f"source{i + 1}" for i in range(nr_sources)]
        )
        source_labels = source_labels or source_names

        sigma = np.fmax(parameters["sigma_x"].values, parameters["sigma_y"].values)
        # 4 sigma rule; a 3D source on a single grid cell spans that cell.
        cell_size = max(
            self.case.config["grid"]["xsize"] / self.case.config["grid"]["itot"],
            self.case.config["grid"]["ysize"] / self.case.config["grid"]["jtot"],
        )
        source_diameter = np.where(np.isnan(sigma), cell_size, 4 * sigma)

        data = {
            "lon": (["source"], np.atleast_1d(np.array(lon, dtype=float))),
            "lat": (["source"], np.atleast_1d(np.array(lat, dtype=float))),
            "source_x0": (["source"], parameters["source_x0"].values),
            "source_y0": (["source"], parameters["source_y0"].values),
            "source_z0": (["source"], parameters["source_z0"].values),
            "label": (
                ["source"],
                np.atleast_1d(np.array(source_labels, dtype=object)),
            ),
            "diameter": (
                ["source"],
                np.atleast_1d(np.array(source_diameter, dtype=float)),
            ),
            "strength": (
                ["source"],
                np.atleast_1d(
                    np.array(
                        src.get_source_strength(self.case, to_unit="kg/h"), dtype=float
                    )
                ),
            ),
        }

        coords = {"source": np.array(source_names, dtype=object)}

        sources = xr.Dataset(data, coords=coords)
        sources.lon.attrs["units"] = "longitude of source"
        sources.lat.attrs["units"] = "latitude of source"
        sources.diameter.attrs["units"] = "m"
        sources.strength.attrs["units"] = "kg h-1"

        for dim in ["x", "y", "z"]:
            sources[f"source_{dim}0"].attrs["units"] = "m"
            sources[f"source_{dim}0"].attrs["description"] = (
                f"{dim} position in MicroHH grid"
            )

        return sources

    def _broadcast_coords_to_2d_grid(
        self, data: xr.Dataset, coord_names: tuple[str, str]
    ) -> xr.Dataset:
        """Broadcast 1D x and y coordinates to a 2D grid.

        Args:
            data:
                Dataset with 1D x and y coordinates.
            coord_names:
                Names of the x and y coordinates in the dataset.

        Returns:
            Dataset with 2D x and y coordinates.
        """
        # Create 2D grids for x and y
        x_2d, y_2d = np.meshgrid(data[coord_names[0]], data[coord_names[1]])

        # Assign the new 2D coordinates
        data = data.assign_coords(x=(coord_names, x_2d), y=(coord_names, y_2d))

        return data

    def convert_to_concentration(
        self,
        data: xr.Dataset,
        gas: str = "ch4",
        to_unit: str = "kg m-3",
        chunks: Optional[Union[str, dict]] = None,
    ) -> xr.Dataset:
        """Convert the gas given in data to concentrations.

        Convert mixing ratio to concentraion using modelled pressure
        and potential temperature.

        Args:
            data:
                Dataset containing the variable which should be converted to
                concentrations.
            gas:
                Gas for which the columns should be computed.
            to_unit:
                Concentration units to which the gas should be converted.
            chunks:
                Chunks used when processing the netCDF files with xarray.
        """
        required_prognostic_vars = [gas, "th"]

        # check if all required prognostic variables are in the dataset
        for var in required_prognostic_vars:
            if var not in data.data_vars:
                logger.info("Adding '%s' to the dataset.", var)
                data = self.combine_prognostic_variables(
                    variables=var, data=data, chunks=chunks
                )

        # check if pressure is in the dataset
        if "phydro" not in data.data_vars:
            logger.info("Adding 'phydro' to the dataset.")
            data = self.add_statistics_variable(data, "/thermo/phydro")

        # convert potential temperature to absolute temperature
        if "ta" not in data.data_vars:
            logger.info("Calculating absolute temperature.")
            data = self.add_absolute_temperature(data)

        from_unit = data[gas].attrs.get("units", None)
        if from_unit is None:
            raise ValueError(f"No units defined for variable '{gas}'.")

        logger.info(
            "Converting %s mixing ratios [%s] to concentrations [%s]. "
            "This might take a while.",
            gas,
            from_unit,
            to_unit,
        )

        data[gas] = ucat.convert_points(
            data[gas],
            from_unit=from_unit,
            to_unit=to_unit,
            molar_mass=gas,
            p=data.phydro,
            T=data.ta,
        )

        return data

    def add_statistics_variable(
        self, data: xr.Dataset, variable_path: str
    ) -> xr.Dataset:
        """Add a variable from the statistics file to the given dataset.

        Args:
            data:
                Dataset to which the variable should be added.
            variable_path:
                Absolute path of the variable in the statistics tree which should
                be added to the dataset.

        Returns:
            Dataset with the added variable, broadcast over the horizontal
            dimensions of `data`.

        Raises:
            ValueError: If `variable_path` is not absolute, does not identify a
                variable, or the variable is not a time-height profile.
        """
        # read in statistics file
        stats = io.open_statistics(case=self.case)
        if not variable_path.startswith("/"):
            raise ValueError(
                f"Variable path '{variable_path}' must be absolute, for example "
                "'/default/u'."
            )
        variable = stats[variable_path]
        if not isinstance(variable, xr.DataArray) or variable.name is None:
            raise ValueError(f"Path '{variable_path}' does not identify a variable.")
        variable_name = variable.name

        vertical_dim = next((dim for dim in ("z", "zh") if dim in variable.dims), None)
        if "time" not in variable.dims or vertical_dim is None:
            raise ValueError(
                f"Statistics variable '{variable_path}' must be a time-height "
                "profile with a 'time' and a 'z' or 'zh' dimension, but has "
                f"dimensions {tuple(str(dim) for dim in variable.dims)}."
            )

        # check if target file has the necessary dimensions:
        for dim in variable.sizes:
            if dim not in data.dims or dim not in data.coords:
                data = data.assign_coords({dim: variable[dim]})

        expanded = variable.expand_dims({"y": data["y"], "x": data["x"]}).transpose(
            "time", vertical_dim, "y", "x"
        )
        expanded.attrs = dict(variable.attrs)
        data[variable_name] = expanded

        return data

    def add_absolute_temperature(self, data: xr.Dataset) -> xr.Dataset:
        """Add absolute temperature derived from potential temperature and pressure.

        Args:
            data: Dataset containing potential temperature and pressure fields,
                or enough metadata to add pressure fields from statistics.

        Returns:
            Dataset with absolute temperature added as ``ta``.
        """
        required_vars = ["phydro", "phydroh"]

        for var in required_vars:
            if var not in data.data_vars:
                logger.info("Adding '%s' to the dataset.", var)
                data = self.add_statistics_variable(
                    data, variable_path=f"/thermo/{var}"
                )

        # Calculate absolute temperature
        data["ta"] = thermodynamics.absolute_temperature(
            potential_temperature=data.th,
            pressure=data.phydro,
            reference_pressure=data.phydroh.sel(zh=0),
        )

        # Add attributes to 'ta' variable
        data["ta"].attrs["long_name"] = "Absolute temperature"
        data["ta"].attrs["units"] = "K"

        return data

    def calculate_3d_tke(
        self, data: xr.Dataset, chunks: Optional[Union[str, dict]] = None
    ) -> xr.Dataset:
        """Calculate the TKE based on the 3D prognostic variables of MicroHH.

        Args:
            data:
                Dataset containing the required variables. If it does not contain
                all variables, they are added.
            chunks:
                Chunks used when processing the netCDF files with xarray.

        Returns:
            Dataset containing TKE as a variable.
        """
        wind_components = ["u", "v", "w"]

        for var in wind_components:
            if var not in data.data_vars:
                data = self.combine_prognostic_variables(
                    variables=var, data=data, chunks=chunks
                )

        # compute temporal deviation for each wind component
        for wind_component in wind_components:
            data[f"{wind_component}_std"] = data[wind_component] - data[
                wind_component
            ].mean(dim="time")
            data[f"{wind_component}_std"].attrs["units"] = data[wind_component].attrs[
                "units"
            ]
            data[f"{wind_component}_std"].attrs["description"] = (
                f"deviation of {wind_component} wind speed from mean"
            )

        # compute TKE
        data["TKE"] = 0.5 * (
            data["u_std"] ** 2 + data["v_std"] ** 2 + data["w_std"] ** 2
        ).mean(dim="time")
        data["TKE"].attrs["units"] = "m2 s-2"
        data["TKE"].attrs["long_name"] = "turbulent kinetic energy"

        return data

    def calculate_mass_budget(
        self, read_method: Literal["binary", "netcdf"] = "binary"
    ) -> dict:
        """Calculate the mass budget of the modelled scalars.

        The budget covers the run of the ``.ini`` file, from ``[time]
        starttime`` to ``endtime`` in steps of ``savetime``. A restarted run,
        like a release leg that starts with zero tracer fields, is compared
        with the mass emitted since its start time.

        Args:
            read_method:
                Method to read the modelled scalar fields. Choose 'binary' to read
                the binary output files or 'netcdf' to read the netCDF output files
                of :meth:`create_3d_output`.

        Returns:
            ``time`` [s] and, per scalar of ``[source] sourcelist``, the mass
            emitted since the start time (``prescribed_<scalar>_mass``) and the
            mass in the domain (``simulated_<scalar>_mass``) [kg].
        """
        stats = io.open_statistics(case=self.case)
        rhoref = cast(xr.DataArray, stats["/default/rhoref"]).values.astype(float)
        zh = cast(xr.DataArray, stats["/zh"]).values.astype(float)
        dz = zh[1:] - zh[:-1]

        itot = self.case.config["grid"]["itot"]
        jtot = self.case.config["grid"]["jtot"]
        ktot = self.case.config["grid"]["ktot"]

        xsize = self.case.config["grid"]["xsize"]
        ysize = self.case.config["grid"]["ysize"]

        dx = xsize / itot
        dy = ysize / jtot

        scalars = np.atleast_1d(self.case.config["source"]["sourcelist"])

        starttime = int(self.case.config["time"].get("starttime", 0))
        time_range = np.arange(
            starttime,
            int(self.case.config["time"]["endtime"] + 1),
            int(self.case.config["time"]["savetime"]),
        )
        # mass per unit mixing ratio of every level [kg (kg kg-1)-1]
        layer_mass = (rhoref * dz)[:, None, None] * dx * dy

        def prescribed_mass(index: int, scalar: str) -> np.ndarray:
            """Return the mass of ``scalar`` emitted since the start time [kg]."""
            if src.is_3d_source(self.case):
                # Several 3D sources can emit the same tracer.
                emitting = src.source_parameters(self.case)["sourcelist"].values
                masses = src.emitted_mass_3d(self.case, time_range)
                masses = masses - src.emitted_mass_3d(self.case, np.array([starttime]))
                return masses[emitting == scalar].sum(axis=0)
            strength = np.atleast_1d(self.case.config["source"]["strength"])
            return np.asarray(strength[index] * (time_range - starttime))

        def read_mass_from_binary(scalar: str, time_range: np.ndarray) -> list[float]:
            """Read scalar mass from MicroHH binary files for each output time."""
            mass_array = []
            dtype = get_dtype()
            for time in time_range:
                fld = np.fromfile(f"{self.case.directory}/{scalar}.{time:07d}", dtype)
                fld = fld.reshape((ktot, jtot, itot))
                mass_array.append(float(np.sum(layer_mass * fld, dtype=float)))
            return mass_array

        def read_mass_from_netcdf(scalar: str, time_range: np.ndarray) -> list[float]:
            """Read scalar mass from NetCDF output for each output time."""
            mass_array = []
            with io.open_microhh_nc(self.case, variable=scalar) as ds:
                # select by value: the file need not start at time 0
                for time in time_range:
                    fld = ds[scalar].sel(time=time).values
                    mass_array.append(float(np.sum(layer_mass * fld, dtype=float)))
            return mass_array

        def get_dtype() -> np.dtype:
            """Return the floating-point dtype used by MicroHH binary output."""
            grid_file = self.case.directory / "grid.0000000"
            return binary_output.Grid(itot, jtot, ktot, filename=grid_file).dtype

        mass_dict: dict[str, object] = {"time": time_range}
        for i, scalar in enumerate(scalars):
            scalar = str(scalar)
            if read_method == "binary":
                simulated_scalar = read_mass_from_binary(scalar, time_range)
            elif read_method == "netcdf":
                simulated_scalar = read_mass_from_netcdf(scalar, time_range)
            else:
                raise ValueError("Unknown read_method: choose 'binary' or 'netcdf'")

            mass_dict[f"prescribed_{scalar}_mass"] = prescribed_mass(i, scalar)
            mass_dict[f"simulated_{scalar}_mass"] = simulated_scalar

        return mass_dict


def merge_restart_statistics(
    stat_file1: Union[str, Path],
    stat_file2: Union[str, Path],
    combined_stat_file: Union[str, Path],
    split_time: int,
) -> None:
    """Merge two MicroHH statistics files from restarted cases into one file.

    Args:
        stat_file1:
            Path to the first statistics file (before restart).
        stat_file2:
            Path to the second statistics file (after restart).
        combined_stat_file:
            Path to the output file where the combined statistics will be saved.
        split_time:
            Time in seconds at which the two files should be merged. Data from
            stat_file1 will be used for time < split_time and data from
            stat_file2 will be used for time >= split_time.
    """
    if Path(combined_stat_file).exists():
        logger.info("%s already exists. Skipping...", combined_stat_file)
        return

    def clean_time(ds: xr.Dataset, times: np.ndarray) -> xr.Dataset:
        """Assign integer-valued time coordinates without float noise."""
        times_clean = np.rint(times).astype(np.int64)

        # Drop any existing time coordinate/variable, then assign the clean one.
        if "time" in ds.coords:
            ds = ds.drop_vars("time")

        return ds.assign_coords(time=("time", times_clean))

    with xr.open_dataset(stat_file1, decode_times=False) as ds1_root:
        times1 = np.rint(ds1_root.time.values).astype(np.int64)

    with xr.open_dataset(stat_file2, decode_times=False) as ds2_root:
        times2 = np.rint(ds2_root.time.values).astype(np.int64)

    with netCDF4.Dataset(stat_file1, "r") as nc:
        group_names = list(nc.groups.keys())

    # Write root group first.
    all_groups = [None, *group_names]

    for i, group in enumerate(all_groups):
        ds1 = xr.open_dataset(stat_file1, group=group, decode_times=False)
        ds2 = xr.open_dataset(stat_file2, group=group, decode_times=False)

        ds1 = clean_time(ds1, times1)
        ds2 = clean_time(ds2, times2)

        ds1_sliced = ds1.where(ds1.time < split_time, drop=True)
        ds2_sliced = ds2.where(ds2.time >= split_time, drop=True)

        ds_out = xr.concat(
            [ds1_sliced, ds2_sliced],
            dim="time",
            data_vars="all",
        )

        # Force the concatenated output coordinate to stay clean.
        ds_out = ds_out.assign_coords(
            time=("time", np.rint(ds_out.time.values).astype(np.int64))
        )

        ds_out = ds_out.transpose(*ds1.dims)

        write_mode = "w" if i == 0 else "a"

        ds_out.to_netcdf(
            combined_stat_file,
            group=group,
            mode=write_mode,
            engine="netcdf4",
        )

        ds1.close()
        ds2.close()

    logger.info("Finished merging into %s", combined_stat_file)


def add_gaussian_noise(
    data: xr.Dataset, var_name: str, gas: str, std: float, noise_units: str
) -> xr.Dataset:
    """Add Gaussian noise to a specified variable in the dataset.

    Args:
        data:
            The dataset containing the variable to which noise will be added.
        var_name:
            The name of the variable to which Gaussian noise will be added.
        gas:
            The gas for which noise is being added.
        std:
            The standard deviation of the Gaussian noise distribution.
        noise_units:
            Unit of the noise added.

    Returns:
        Dataset with the specified variable modified to include Gaussian noise.
    """
    # Create a deep copy of the dataset to avoid modifying the original in-place
    data_copy = data.copy(deep=True)

    # convert noise to same unit as data
    data_units = data_copy[var_name].attrs.get("units", None)

    if data_units is None:
        raise ValueError(
            f"Units for variable '{var_name}' are not defined in the dataset."
        )

    std_conv = ucat.convert_columns(
        std, from_unit=noise_units, to_unit=data_units, molar_mass=gas
    )

    # assume no bias (center = 0) but noise (= std_conv)
    noise = np.random.normal(0, std_conv, data_copy[var_name].size)
    noise = noise.reshape(data_copy[var_name].shape)

    data_copy[var_name] = data_copy[var_name] + noise
    data_copy[var_name].attrs.update(data_copy[var_name].attrs)
    data_copy[var_name].attrs["noise_level"] = std_conv

    # add std_conv for variable based on artificial noise
    data_copy[f"{var_name}_precision"] = (
        data_copy[var_name].dims,
        np.full_like(data_copy[var_name], std_conv),
    )
    data_copy[f"{var_name}_precision"].attrs["units"] = data_units

    return data_copy


def degrade_resolution(
    data: xr.Dataset, zonal_res: int, meridional_res: int
) -> xr.Dataset:
    """Degrade resolution of gridded output by aggregating pixels.

    The input may still use native MicroHH ``x``/``y`` dimensions or already
    use converted ``nrows``/``nobs`` dimensions with two-dimensional coordinate
    variables such as ``lon``, ``lat``, ``x``, and ``y``.

    Args:
        data: 3D or 2D gridded data.
        zonal_res:
            Number of pixels in zonal direction which should be aggregated.
        meridional_res:
            Number of pixels in meridional direction which should be aggregated.

    Returns:
        Data with coarser resolution.
    """
    if zonal_res < 1 or meridional_res < 1:
        raise ValueError("zonal_res and meridional_res must be positive integers.")

    zonal_dim, meridional_dim = _get_horizontal_dims(data)
    degraded_data = data.coarsen(
        {zonal_dim: zonal_res, meridional_dim: meridional_res},
        boundary="trim",
    ).mean(keep_attrs=True)  # pyright: ignore[reportAttributeAccessIssue]

    return degraded_data


def _get_horizontal_dims(data: xr.Dataset) -> tuple[str, str]:
    """Return zonal and meridional dimension names for a gridded dataset."""
    candidates = (
        ("x", "y"),
        ("nobs", "nrows"),
        ("lon", "lat"),
        ("longitude", "latitude"),
    )

    for zonal_dim, meridional_dim in candidates:
        if zonal_dim in data.sizes and meridional_dim in data.sizes:
            return zonal_dim, meridional_dim

    raise ValueError(
        "Unknown spatial dimensions. Expected one of "
        "('x', 'y'), ('nobs', 'nrows'), ('lon', 'lat'), or "
        f"('longitude', 'latitude'); got {dict(data.sizes)}."
    )


def format_data_for_cdo(
    data_coord: xr.Dataset,
    out_path: Optional[Union[str, Path]] = None,
    save: bool = True,
) -> xr.Dataset:
    """Return a lazy, CF-compatible dataset suitable for CDO remapping.

    Args:
        data_coord: Dataset with two-dimensional ``lon`` and ``lat`` variables.
        out_path: Path where the formatted dataset should be saved. Required
            only when ``save`` is true.
        save: Whether to save the formatted dataset to out_path.

    Returns:
        Shallow dataset copy with CDO-compatible dimensions, attributes, and
        encodings. Lazy source arrays remain lazy.

    Raises:
        ValueError: If the horizontal geometry or output arguments are invalid.
    """
    if "lon" not in data_coord or "lat" not in data_coord:
        raise ValueError("CDO data must contain 'lon' and 'lat' variables.")
    if data_coord["lon"].ndim != 2 or data_coord["lon"].dims != data_coord["lat"].dims:
        raise ValueError(
            "lon and lat must be two-dimensional with matching dimensions."
        )

    horizontal_dims = data_coord["lon"].dims
    has_lonc = "lonc" in data_coord
    has_latc = "latc" in data_coord
    if has_lonc != has_latc:
        raise ValueError("lonc and latc must either both be present or both be absent.")
    if has_lonc:
        for name in ("lonc", "latc"):
            bounds = data_coord[name]
            if (
                bounds.ndim != 3
                or bounds.dims[:2] != horizontal_dims
                or bounds.shape[-1] != 4
            ):
                raise ValueError(
                    f"{name} must use the lon/lat dimensions followed by four vertices."
                )

    ds = data_coord.copy(deep=False)
    if "vertices" not in ds.dims and "corners" in ds.dims:
        ds = ds.rename({"corners": "vertices"})
    ds = ds.drop_vars(["x", "y"], errors="ignore")

    for name in list(ds.data_vars):
        if name in {"lonc", "latc", "time"}:
            continue
        variable = ds[name]
        if not set(horizontal_dims).issubset(variable.dims):
            continue
        output_dims = (
            tuple(dim for dim in variable.dims if dim not in horizontal_dims)
            + horizontal_dims
        )
        original_dims = variable.dims
        if original_dims != output_dims:
            variable = variable.transpose(*output_dims)
        variable = variable.copy(deep=False)
        variable.attrs = {**variable.attrs, "coordinates": "lat lon"}
        variable.encoding = _cdo_safe_encoding(
            variable.encoding, original_dims=original_dims, output_dims=output_dims
        )
        ds[name] = variable

    if "time" in ds.coords:
        time = ds["time"].copy(deep=False)
        time.attrs = dict(time.attrs)
        time.encoding = _cdo_safe_encoding(
            time.encoding, original_dims=time.dims, output_dims=time.dims
        )
        if np.issubdtype(time.dtype, np.datetime64):
            time.attrs.pop("units", None)
            time.attrs.pop("calendar", None)
            time.encoding.update(
                {
                    "units": "seconds since 1970-01-01 00:00:00",
                    "calendar": "proleptic_gregorian",
                }
            )
        ds["time"] = time

    targets = {
        "lon": {
            "units": "degrees_east",
            "standard_name": "longitude",
            "bounds": "lonc",
        },
        "lat": {
            "units": "degrees_north",
            "standard_name": "latitude",
            "bounds": "latc",
        },
        "lonc": {"units": "degrees_east"},
        "latc": {"units": "degrees_north"},
    }
    for var_name, new_attrs in targets.items():
        if var_name in ds.variables:
            variable = ds[var_name].copy(deep=False)
            variable.attrs = {**variable.attrs, **new_attrs}
            variable.attrs.pop("coordinates", None)
            variable.encoding = _cdo_safe_encoding(
                variable.encoding,
                original_dims=variable.dims,
                output_dims=variable.dims,
            )
            ds[var_name] = variable

    if save:
        if out_path is None:
            raise ValueError("out_path is required when save=True.")
        output_path = Path(out_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(output_path)

    return ds


def _cdo_safe_encoding(
    encoding: dict[str, object],
    original_dims: tuple[Hashable, ...],
    output_dims: tuple[Hashable, ...],
) -> dict[str, object]:
    """Keep portable NetCDF encodings and reorder dimension-based chunks."""
    supported = {
        "_FillValue",
        "add_offset",
        "chunksizes",
        "complevel",
        "contiguous",
        "dtype",
        "endian",
        "fletcher32",
        "least_significant_digit",
        "quantize_mode",
        "scale_factor",
        "shuffle",
        "significant_digits",
        "zlib",
    }
    cleaned = {key: value for key, value in encoding.items() if key in supported}
    chunksizes = cleaned.get("chunksizes")
    if chunksizes is not None and original_dims != output_dims:
        if isinstance(chunksizes, (tuple, list)) and len(chunksizes) == len(
            original_dims
        ):
            chunks = tuple(chunksizes)
            chunks_by_dim = dict(zip(original_dims, chunks))
            cleaned["chunksizes"] = tuple(chunks_by_dim[dim] for dim in output_dims)
        else:
            cleaned.pop("chunksizes")
    if cleaned.get("contiguous") and "chunksizes" in cleaned:
        cleaned.pop("contiguous")
    return cleaned


def create_2d_3d_output_script(
    cases: list[init.Case],
    alps_setup: cscs.AlpsSetup,
    scratch_path: Union[str, Path],
    py_file_path: Union[str, Path],
    python_path: Union[str, Path],
    vars_3d: Union[str, list[str]],
    vars_2d: Union[str, list[str]],
    sample_time: Optional[int] = None,
    job_name: str = "create_2d_3d_output",
    overwrite: bool = False,
) -> cscs.SlurmJob:
    """Create a SLURM script to create 2D and 3D output for cases in parallel.

    The generated script launches one unbuffered Python process per case in the
    background and waits for all cases to finish. Running Python with ``-u``
    ensures that logging and print output from the 2D/3D conversion functions is
    written to the SLURM ``.out`` file while the job is still running.

    Args:
        cases:
            Cases to post-process. All cases are launched in parallel.
        alps_setup:
            Alps setup used to create the SLURM script header.
        scratch_path:
            Directory where the SLURM script and output file are written.
        py_file_path:
            Path to the Python script that creates the 2D and 3D output.
        python_path:
            Python executable to use.
        vars_3d:
            Variables to create 3D output for.
        vars_2d:
            Variables to create 2D output for.
        sample_time:
            Sampling interval passed to the processing script.
        job_name:
            Name of the SLURM job and script.
        overwrite:
            Overwrite an existing script.

    Returns:
        Path to the created SLURM script.
    """
    if not cases:
        raise ValueError("At least one case is required.")

    # check if cpus_per_task in alps_setup has been set and is sufficient for
    # the number of cases and variables
    ncases = len(utils.object_to_list(cases))
    nvars = len(utils.object_to_list(vars_3d))
    ncpus_per_task = alps_setup.cpus_per_task

    if ncpus_per_task is not None and ncpus_per_task < ncases * nvars:
        logger.warning(
            "cpus_per_task in alps_setup is set to %d, but %d CPUs are required to "
            "process all variables in parallel. cpus_per_task will be set to %d.",
            ncpus_per_task,
            ncases * nvars,
            ncases * nvars,
        )
        alps_setup.cpus_per_task = ncases * nvars
    if ncpus_per_task is None:
        alps_setup.cpus_per_task = ncases * nvars
        logger.info(
            "cpus_per_task in alps_setup is not set. Setting it to %d.",
            ncases * nvars,
        )

    job_name_formatted = job_name.replace(" ", "_").replace("-", "_")
    job_file = Path(scratch_path, f"{job_name_formatted}.sbatch")

    if job_file.exists() and not overwrite:
        logger.info("Reading existing bash script %s", job_file)
        return cscs.SlurmJob(job_file, ssh_connect=alps_setup.ssh_connect)

    commands = _get_2d_3d_output_commands(
        cases=cases,
        py_file_path=py_file_path,
        python_path=python_path,
        vars_3d=[str(var) for var in utils.object_to_list(vars_3d)],
        vars_2d=[str(var) for var in utils.object_to_list(vars_2d)],
        sample_time=sample_time,
    )

    job = alps_setup.create_sbatch_script(
        commands=commands,
        job_name=job_name_formatted,
        file_path=job_file,
        scratch_path=scratch_path,
    )

    return job


def _get_2d_3d_output_commands(
    cases: list[init.Case],
    py_file_path: Union[str, Path],
    python_path: Union[str, Path],
    vars_3d: list[str],
    vars_2d: list[str],
    sample_time: Optional[int] = None,
) -> list[str]:
    commands = [
        "# Define post-processing script and variables",
        f"SCRIPT={shlex.quote(str(py_file_path))}",
        f"PY_PATH={shlex.quote(str(python_path))}",
        "VARS_3D=(",
    ]

    for var in vars_3d:
        commands.append(f"    {shlex.quote(var)}")

    commands.extend(
        [
            ")",
            "VARS_2D=(",
        ]
    )

    for var in vars_2d:
        commands.append(f"    {shlex.quote(var)}")

    commands.extend(
        [
            ")",
            "",
            "CASE_DIRS=(",
        ]
    )

    for case in cases:
        commands.append(f"    {shlex.quote(str(case.directory))}")

    commands.extend(
        [
            ")",
            "",
            f"# Launch all {len(cases)} cases in the background",
            'for CASE_DIR in "${CASE_DIRS[@]}"; do',
            '    "$PY_PATH" -u "$SCRIPT" \\',
            '        --directory "$CASE_DIR" \\',
            '        --vars_3d "${VARS_3D[@]}" \\',
            '        --vars_2d "${VARS_2D[@]}" \\',
        ]
    )

    if sample_time is not None:
        commands.append(f"        --sample_time {sample_time} &")
    else:
        commands[-1] = '        --vars_2d "${VARS_2D[@]}" &'

    commands.extend(
        [
            "done",
            "",
            "# Wait for all background jobs to finish",
            "wait",
            'echo "All cases completed."',
        ]
    )

    return commands


def submit_output_conversion(
    cases: Union[init.Case, Sequence[init.Case]],
    alps_setup: cscs.AlpsSetup,
    after: Optional[
        Union[int, cscs.SlurmJob, Sequence[Union[int, cscs.SlurmJob]]]
    ] = None,
    dependency_type: str = "afterok",
    vars_3d: Optional[Union[str, list[str]]] = None,
    vars_2d: Optional[Union[str, list[str]]] = None,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    sample_time_3d: Optional[float] = None,
    sample_time_2d: Optional[float] = None,
    restart: bool = False,
    existing_output: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
    overwrite: bool = False,
    nprocs: Optional[int] = None,
    python_path: Union[str, Path] = sys.executable,
    scratch_path: Optional[Union[str, Path]] = None,
    job_name: str = "convert_output",
    start_job: bool = True,
) -> cscs.SlurmJob:
    """Write and submit a Slurm job that converts binary output to NetCDF.

    The job runs ``python -m microhh_processing_chain.convert_output`` for
    every case at the same time, waits for all of them and fails if one of
    them could not write a file. Without further arguments, every time of
    every 3D dump (``[dump] dumplist``) and cross-section (``[cross]
    crosslist``) of each case's .ini file is converted, from ``[time]
    starttime`` to ``[time] endtime``.

    Give the simulation job as ``after`` to start the conversion when the
    simulation has finished. Slurm dependencies only work within one cluster,
    so ``alps_setup`` must be on the cluster of the simulation; a dependency
    on another cluster raises ``ValueError`` (see :meth:`cscs.SlurmJob.start`).
    With the default ``afterok``, Slurm cancels the conversion job if the
    simulation fails, including when it hits the Slurm time limit.

    For a restart, set ``restart``: the times after the last time of the
    existing NetCDF files are added to them. If the restart runs in the same
    case directory, the start time in its .ini file is the restart time, so
    the default times are the new ones. If it runs in a new case directory,
    give the directories with the existing files as ``existing_output``.

    Args:
        cases: Cases to convert, one process each.
        alps_setup: Alps setup of the job. Its ``cpus_per_task`` are split
            over the cases.
        after: Job ID, job handle, or several of them, that must finish
            before the conversion starts. None starts it at once.
        dependency_type: Slurm dependency type, e.g. ``afterok`` or
            ``afterany``.
        vars_3d: 3D variables. Defaults to ``[dump] dumplist`` of each case;
            an empty list skips the 3D output.
        vars_2d: Cross-section variables. Defaults to ``[cross] crosslist`` of
            each case; an empty list skips the cross-sections.
        start_time: First time to convert [s]. Defaults to ``[time]
            starttime``.
        end_time: Last time to convert [s]. Defaults to ``[time] endtime``.
        sample_time_3d: Interval of the 3D output [s]. Defaults to ``[dump]
            sampletime``.
        sample_time_2d: Interval of the cross-sections [s]. Defaults to
            ``[cross] sampletime``.
        restart: Append to existing NetCDF files instead of skipping them.
        existing_output: Directory with the existing NetCDF files, one per
            case, for a restart in a new case directory. Defaults to the case
            directories.
        overwrite: Overwrite existing NetCDF files.
        nprocs: Worker processes per case. Defaults to ``cpus_per_task`` of
            ``alps_setup`` divided by the number of cases. Each worker holds
            one 3D field in memory, unless fewer variables are converted.
        python_path: Python executable with this package installed.
        scratch_path: Directory of the batch script and its Slurm output.
            Defaults to the case directory for one case and to the common
            parent directory for several.
        job_name: Name of the Slurm job and the batch script.
        start_job: Submit the job.

    Returns:
        Handle of the batch script, submitted if ``start_job`` is set.

    Raises:
        ValueError: If no case is given, if ``existing_output`` is given
            without ``restart``, does not have one entry per case or lists a
            directory twice, if both
            ``restart`` and ``overwrite`` are set, or if a dependency is
            invalid.
    """
    case_list = [cases] if isinstance(cases, init.Case) else list(cases)
    if not case_list:
        raise ValueError("At least one case is required.")
    if restart and overwrite:
        raise ValueError("'restart' and 'overwrite' cannot both be set.")

    output_directories: list[Optional[Path]] = [None] * len(case_list)
    if existing_output is not None:
        if not restart:
            raise ValueError("'existing_output' is only used with 'restart'.")
        if isinstance(existing_output, (str, Path)):
            existing_list = [Path(existing_output)]
        else:
            existing_list = [Path(directory) for directory in existing_output]
        if len(existing_list) != len(case_list):
            raise ValueError(
                f"'existing_output' has {len(existing_list)} entries, but "
                f"{len(case_list)} cases are given. Give one directory per case."
            )
        # Two processes appending to the same files would corrupt them.
        if len({path.resolve() for path in existing_list}) != len(existing_list):
            raise ValueError("'existing_output' lists a directory more than once.")
        output_directories = list(existing_list)

    ncases = len(case_list)
    cpus_per_task = alps_setup.cpus_per_task
    if nprocs is None:
        nprocs = max(1, cpus_per_task // ncases) if cpus_per_task else 1
    if nprocs < 1:
        raise ValueError("'nprocs' must be at least 1.")

    if scratch_path is None:
        if ncases == 1:
            scratch_path = case_list[0].directory
        else:
            scratch_path = Path(
                os.path.commonpath([str(case.directory) for case in case_list])
            )

    case_args = []
    for case, output_directory in zip(case_list, output_directories):
        args = ["--directory", str(case.directory)]
        for flag, variables in (("--vars_3d", vars_3d), ("--vars_2d", vars_2d)):
            if variables is not None:
                variable_list = [str(var) for var in np.atleast_1d(variables)]
                args += [flag, *(variable_list or ["none"])]
        for flag, value in (
            ("--start_time", start_time),
            ("--end_time", end_time),
            ("--sample_time_3d", sample_time_3d),
            ("--sample_time_2d", sample_time_2d),
        ):
            if value is not None:
                args += [flag, repr(float(value))]
        args += ["--nprocs", str(nprocs)]
        if restart:
            args.append("--append")
        if overwrite:
            args.append("--overwrite")
        if output_directory is not None:
            args += ["--output_directory", str(output_directory)]
        case_args.append(args)

    commands = _get_output_conversion_commands(
        case_args=case_args,
        python_path=python_path,
        threads=max(1, cpus_per_task // (ncases * nprocs)) if cpus_per_task else 1,
    )

    job_name_formatted = job_name.replace(" ", "_").replace("-", "_")
    job = alps_setup.create_sbatch_script(
        commands=commands,
        job_name=job_name_formatted,
        file_path=Path(scratch_path, f"{job_name_formatted}.sbatch"),
        scratch_path=scratch_path,
    )

    if start_job:
        job_id = job.start(dependency=after, dependency_type=dependency_type)
        logger.info("Submitted output conversion job %s (%s).", job_id, job.path)
    elif after is not None:
        logger.warning(
            "The job is not submitted, so 'after' is not used. Submit it with "
            "job.start(dependency=..., dependency_type=...)."
        )

    return job


def _get_output_conversion_commands(
    case_args: list[list[str]], python_path: Union[str, Path], threads: int
) -> list[str]:
    """Return the shell commands that convert the output of several cases.

    Args:
        case_args: Arguments of ``convert_output`` for each case.
        python_path: Python executable.
        threads: Threads of the numerical libraries in each process.

    Returns:
        Shell commands that start one background process per case, wait for
        all of them and exit with status 1 if one failed.
    """
    commands = [
        f"PY_PATH={shlex.quote(str(python_path))}",
        "",
        "# Split the cores over the processes so that the thread pools of the",
        "# numerical libraries do not oversubscribe the node.",
        f"export OMP_NUM_THREADS={threads}",
        "export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS",
        "export MKL_NUM_THREADS=$OMP_NUM_THREADS",
        "",
        f"# Convert the output of {len(case_args)} case(s), one process per case",
        "pids=()",
    ]
    for args in case_args:
        parts = ['"$PY_PATH" -u -m microhh_processing_chain.convert_output']
        index = 0
        while index < len(args):
            # Keep every option on one line with its values.
            values = [args[index]]
            index += 1
            while index < len(args) and not args[index].startswith("--"):
                values.append(args[index])
                index += 1
            parts.append(shlex.join(values))
        commands.append(" \\\n    ".join(parts) + " &")
        commands.append("pids+=($!)")

    commands.extend(
        [
            "",
            "# Wait for all cases, propagating any failure",
            "rc=0",
            'for pid in "${pids[@]}"; do',
            '    wait "$pid" || rc=1',
            "done",
            "",
            "if [ $rc -eq 0 ]; then",
            '    echo "All cases completed."',
            "else",
            '    echo "One or more cases FAILED." >&2',
            "fi",
            "exit $rc",
        ]
    )
    return commands


__all__ = [
    "PostProcessing",
    "add_gaussian_noise",
    "create_2d_3d_output_script",
    "degrade_resolution",
    "format_data_for_cdo",
    "merge_restart_statistics",
    "submit_output_conversion",
]
