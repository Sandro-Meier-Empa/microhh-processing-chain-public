"""Input and output helpers for MicroHH case files."""

import re
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union, cast

import microhhpy  # pyright: ignore[reportMissingImports]
import numpy as np
import pandas as pd
import xarray as xr

if TYPE_CHECKING:
    from microhh_processing_chain.initialisation import Case


def open_microhh_nc(
    case: "Case",
    variable: str,
    chunks: Optional[Union[str, dict[str, int]]] = None,
) -> xr.Dataset:
    """Open a .nc file related to MicroHH output.

    Args:
        case: :class:`Case` containing the output directory.
        variable: Variable name to open.
        chunks: Chunking strategy passed to xarray.

    Returns:
        Opened NetCDF dataset.

    Raises:
        FileNotFoundError: If the requested NetCDF file does not exist.
    """
    file_path = Path(case.directory, f"{variable}.nc")

    if not file_path.exists():
        # List all .nc files in the directory
        nc_files = [f.name for f in Path(case.directory).glob("*.nc")]
        nc_list = ", ".join(nc_files) if nc_files else "No .nc files found."

        raise FileNotFoundError(
            f"Variable '{variable}' not found in {case.directory}. "
            f"Available .nc files: {nc_list}"
        )

    try:
        data = xr.open_dataset(file_path, engine="netcdf4", chunks=chunks)
    except ValueError:
        data = xr.open_dataset(
            file_path, engine="netcdf4", chunks=chunks, decode_times=False
        )

    return data


def open_initial_cond(case: "Case") -> xr.DataTree:
    """Open the NetCDF file containing the initial conditions.

    Access variables by their absolute group path. Extract a group's dataset
    from its node's :attr:`~xarray.DataTree.dataset` property; the tree's own
    :attr:`~xarray.DataTree.dataset` property contains the root dataset.

    Args:
        case: :class:`Case` for which the initial conditions should be read.

    Returns:
        Initial conditions with the NetCDF group structure preserved. The soil
        levels of the ``soil`` group are renamed from ``z`` to ``z_soil``.

    Examples:
        >>> tree = open_initial_cond(case)
        >>> u = tree["/init/u"]
        >>> initial_profiles = tree["/init"].dataset
        >>> root = tree.dataset
    """
    groups = xr.open_groups(case.initial_conditions_file_path, decode_times=False)
    # MicroHH's soil group reuses the dimension name "z" for the soil levels,
    # which conflicts with the atmospheric "z" of the root group in a DataTree.
    if "/soil" in groups:
        groups["/soil"] = groups["/soil"].rename({"z": "z_soil"})
    return xr.DataTree.from_dict(groups)


def open_statistics(case: "Case") -> xr.DataTree:
    """Open the NetCDF file containing model-run statistics.

    Access variables by their absolute group path. Extract a group's dataset
    from its node's :attr:`~xarray.DataTree.dataset` property; the tree's own
    :attr:`~xarray.DataTree.dataset` property contains the root dataset.

    Returns:
        Statistics with the NetCDF group structure preserved.

    Examples:
        >>> tree = open_statistics(case)
        >>> u = tree["/default/u"]
        >>> default_statistics = tree["/default"].dataset
        >>> root = tree.dataset
    """
    return xr.open_datatree(case.statistics_file_path, decode_times=False)


def statistics_file_paths(case: "Case", group: str = "default") -> list[Path]:
    """Return the statistics files of every leg of a run, in time order.

    MicroHH starts a new ``<name>.<group>.<starttime>.nc`` at every restart,
    and :attr:`Case.statistics_file_path` names only the leg of the current
    ``[time] starttime``.

    Args:
        case: :class:`Case` containing the output directory.
        group: Statistics mask in the file name, e.g. ``"default"``.

    Returns:
        Paths sorted by the start time in the file name; empty if there are
        none.
    """
    pattern = re.compile(rf"^{re.escape(case.name)}\.{re.escape(group)}\.(\d+)\.nc$")
    found = []
    for path in Path(case.directory).iterdir():
        match = pattern.match(path.name)
        if match:
            found.append((int(match.group(1)), path))
    return [path for _, path in sorted(found)]


def open_statistics_profiles(case: "Case", group: str = "default") -> xr.Dataset:
    """Open one statistics group across every leg of a restarted run.

    The legs are concatenated along ``time``. Where two legs hold the same
    time, the sample of the later leg is kept.

    Args:
        case: :class:`Case` containing the output directory.
        group: Statistics mask in the file name and NetCDF group to read.

    Returns:
        Dataset of the group with the root coordinates (``time``, ``z``, ...)
        and strictly increasing ``time`` in model seconds.

    Raises:
        FileNotFoundError: If the case directory holds no statistics file of
            the group.
    """
    paths = statistics_file_paths(case, group)
    if not paths:
        raise FileNotFoundError(
            f"No statistics files '{case.name}.{group}.*.nc' in {case.directory}."
        )
    legs = [
        xr.open_datatree(path, decode_times=False)[f"/{group}"].to_dataset()
        for path in paths
    ]
    if len(legs) == 1:
        return legs[0]
    combined = xr.concat(
        legs,
        dim="time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="override",
    )
    times = np.asarray(combined["time"].values)
    # Later legs come last; keep the last occurrence of a repeated time.
    _, first_in_reversed = np.unique(times[::-1], return_index=True)
    keep = np.sort(times.size - 1 - first_in_reversed)
    return combined.isel(time=keep).sortby("time")


def open_microhh_out(case: "Case") -> pd.DataFrame:
    """Parse a MicroHH case.out file into a pandas DataFrame.

    Adds:
    - CPUT: cumulative CPU time
    - SDPD: simulated days per day

    Args:
        case: :class:`Case` containing the output file.

    Returns:
        Parsed output table with derived runtime columns.
    """
    df = pd.read_csv(case.out_file_path, sep=r"\s+")

    # for restarted simulations, the column names are written again in the
    # middle of the file
    bad_mask = pd.isna(pd.to_numeric(df["TIME"], errors="coerce")) & df["TIME"].notna()
    df_clean = df[~bad_mask]

    # ensure all numeric columns are numeric again
    df_clean = cast(pd.DataFrame, df_clean.apply(pd.to_numeric))

    df_clean["CPUT"] = df_clean["CPUDT"].cumsum()

    dtime = df_clean["TIME"].diff()
    df_clean["SDPD"] = dtime / df_clean["CPUDT"]

    df_clean.loc[0, "SDPD"] = 0.0

    return df_clean


def parse_gpu_memory(path: str | Path) -> pd.DataFrame:
    """Parse GPU memory information from a MicroHH ``.out`` file.

    Args:
        path: Path to the MicroHH output file.

    Returns:
        One-row DataFrame with the following columns:

        - ``total_memory_gib``: Total GPU memory.
        - ``available_pre_fft_gib``: GPU memory available before FFT setup.
        - ``memory_margin_gib``: GPU memory reserved as a safety margin.
        - ``available_post_fft_gib``: GPU memory available after FFT setup.
        - ``cufft_strategy``: cuFFT memory-management strategy selected by
          MicroHH.
    """
    text = Path(path).read_text()

    patterns = {
        "total_memory": r"Total memory\s*=\s*(\d+)",
        "available_pre_fft": r"Available memory pre-FFT\s*=\s*(\d+)",
        "memory_margin": r"Memory margin\s*=\s*(\d+)",
        "available_post_fft": r"Available memory post-FFT\s*=\s*(\d+)",
    }

    data = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        data[f"{key}_gib"] = (
            round(int(match.group(1)) / 1024**3, 2) if match else float("nan")
        )

    strategy = re.search(r"cuFFT strategy:\s*(.+)", text)
    data["cufft_strategy"] = strategy.group(1).strip() if strategy else None

    return pd.DataFrame([data])


@wraps(microhhpy.io.save_case_input)
def save_case_input(
    case_name: str,
    output_dir: Union[str, Path],
    init_profiles: Optional[dict[str, Any]],
    tdep_surface: Optional[dict[str, Any]] = None,
    tdep_ls: Optional[dict[str, Any]] = None,
    tdep_source: Optional[dict[str, Any]] = None,
    tdep_chem: Optional[dict[str, Any]] = None,
    tdep_aerosol: Optional[dict[str, Any]] = None,
    tdep_radiation: Optional[dict[str, Any]] = None,
    radiation: Optional[dict[str, Any]] = None,
    soil: Optional[dict[str, Any]] = None,
    source: Optional[dict[str, Any]] = None,
    trajectories: Optional[dict[str, Any]] = None,
    overwrite: bool = False,
) -> None:
    """Save a MicroHH ``case_input.nc`` file via microhhpy."""
    nc_name = Path(output_dir) / f"{case_name}_input.nc"

    if nc_name.exists() and not overwrite:
        raise FileExistsError(
            f"File {nc_name} already exists. Use overwrite=True to overwrite."
        )
    elif nc_name.exists() and overwrite:
        nc_name.unlink()

    microhhpy.io.save_case_input(
        case_name=case_name,
        init_profiles=init_profiles,
        tdep_surface=tdep_surface,
        tdep_ls=tdep_ls,
        tdep_source=tdep_source,
        tdep_chem=tdep_chem,
        tdep_aerosol=tdep_aerosol,
        tdep_radiation=tdep_radiation,
        radiation=radiation,
        soil=soil,
        source=source,
        trajectories=trajectories,
        output_dir=str(output_dir),
    )


def open_jobreport(path: Union[str, Path]) -> pd.DataFrame:
    """Open a jobreport file as a pandas DataFrame.

    Args:
        path: CSV file or directory containing a single jobreport CSV file.

    Returns:
        Jobreport table with parsed start, end, and runtime columns.

    Raises:
        FileNotFoundError: If no jobreport CSV file is found.
        FileExistsError: If multiple jobreport CSV files are found.
    """
    path = Path(path)

    if path.is_file() and path.suffix == ".csv":
        csv_file = path
    else:
        # get the csv file in the directory
        csv_files = list(path.glob("jobreport*/*/*.csv"))

        if not csv_files:
            raise FileNotFoundError(f"No jobreport .csv file found in {path}")

        if len(csv_files) > 1:
            raise FileExistsError(f"Multiple .csv files found in {path}.")

        csv_file = csv_files[0]

    df = pd.read_csv(csv_file)
    df["startTime"] = pd.to_datetime(df["startTime"], unit="us")
    df["endTime"] = pd.to_datetime(df["endTime"], unit="us")
    df["runTime"] = df["endTime"] - df["startTime"]

    return df


__all__ = [
    "open_initial_cond",
    "open_jobreport",
    "open_microhh_nc",
    "open_microhh_out",
    "open_statistics",
    "open_statistics_profiles",
    "parse_gpu_memory",
    "save_case_input",
    "statistics_file_paths",
]
