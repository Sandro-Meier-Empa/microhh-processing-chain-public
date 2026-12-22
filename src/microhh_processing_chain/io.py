"""Input and output helpers for MicroHH case files."""

import re
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union, cast

import microhhpy
import numpy as np
import pandas as pd
import xarray as xr

from microhh_processing_chain import binary_output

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


def _open_grid(case: "Case") -> binary_output.Grid:
    """Open ``grid.0000000`` of a case with the grid settings of its namelist."""
    grid = case.config["grid"]
    return binary_output.Grid(
        int(grid["itot"]),
        int(grid["jtot"]),
        int(grid["ktot"]),
        order=int(grid.get("swspatialorder", 2)),
        filename=case.directory / "grid.0000000",
    )


def _output_time(case: "Case", time: float) -> tuple[int, float]:
    """Return the time in file names and the time [s] it stands for."""
    iotimeprec = case.config.get("time", "iotimeprec", 0) or 0
    otime = round(time / 10**iotimeprec)
    return otime, float(otime * 10.0**iotimeprec)


def _raw_data_array(
    values: np.ndarray,
    dims: tuple[str, ...],
    grid: binary_output.Grid,
    variable: str,
    time: float,
    indices: Optional[dict[str, list[int]]] = None,
) -> xr.DataArray:
    """Attach the grid coordinates [m] and the time [s] to raw values.

    Args:
        values: Values with one axis per name in ``dims``.
        dims: Dimension names, e.g. ``("z", "y", "xh")``.
        grid: Grid of the run.
        variable: Name of the array.
        time: Output time [s].
        indices: Grid indices of a dimension that does not start at index 0
            and run without gaps, as the sliced dimension of a cross-section.
    """
    coords: dict[str, Any] = {}
    for name, size in zip(dims, values.shape):
        index = (indices or {}).get(name, slice(size))
        coords[name] = (name, grid.dim[name][index], {"units": "m"})
    coords["time"] = ((), time, {"units": "seconds since start"})
    return xr.DataArray(values, coords=coords, dims=dims, name=variable)


def read_cross_section(
    case: "Case", variable: str, time: float, mode: str = "xy"
) -> xr.DataArray:
    """Read the raw cross-sections of a variable at one output time.

    The files ``<variable>.<mode>.<halflevel>.<index>.<time>`` are read
    directly, without converting the run to NetCDF. The result has the
    dimensions and coordinates of ``<variable>.<mode>.nc`` written by
    :func:`~microhh_processing_chain.binary_output.convert_cross_sections`,
    selected at ``time``, and keeps the precision of the run.

    Args:
        case: :class:`Case` with the output directory and namelist.
        variable: Variable name, e.g. ``"u"`` or ``"ch4_path"``.
        time: Output time [s].
        mode: Cross-section mode: ``"xy"``, ``"xz"`` or ``"yz"``.

    Returns:
        The cross-sections with dimensions ``(z, y, x)``, where the sliced
        dimension (``z`` for xy, ``y`` for xz, ``x`` for yz) holds all slices
        found on disk from the lowest index up. A surface field such as a
        vertical integral has dimensions ``(y, x)``. Staggered dimensions are
        named ``xh``, ``yh`` and ``zh``.

    Raises:
        ValueError: If ``mode`` is invalid.
        FileNotFoundError: If there is no cross-section at ``time``.
        EOFError: If a file holds fewer values than the grid of the case.
    """
    if mode not in binary_output.CROSS_MODES:
        raise ValueError('"mode" should be in {"xy", "xz", "yz"}')

    grid = _open_grid(case)
    otime, seconds = _output_time(case, time)

    # File names end in <halflevel>.<index>.<time>; a surface field has no index.
    prefix = f"{variable}.{mode}."
    pattern = f"{prefix}*.{otime:07d}"
    tags = [
        path.name[len(prefix) :].split(".") for path in case.directory.glob(pattern)
    ]
    tags = sorted(tag for tag in tags if len(tag) in (2, 3))
    if len(tags) == 0:
        raise FileNotFoundError(f"Cannot find {pattern} in {case.directory}")

    halflevel = tags[0][0]
    at_surface = len(tags[0]) == 2
    dims = binary_output.cross_dim_names(halflevel, at_surface)
    config = case.config["grid"]
    sizes = {
        "z": int(config["ktot"]),
        "y": int(config["jtot"]),
        "x": int(config["itot"]),
    }
    sliced = binary_output.CROSS_SLICED_DIM[mode]
    shape = [sizes[name[0]] for name in dims if at_surface or name[0] != sliced]

    slices = []
    for tag in tags:
        reader = binary_output.BinaryReader(
            grid, case.directory / (prefix + ".".join(tag))
        )
        slices.append(reader.read(int(np.prod(shape))).reshape(shape))
    if at_surface:
        return _raw_data_array(slices[0], dims, grid, variable, seconds)

    axis = [name[0] for name in dims].index(sliced)
    indices = {dims[axis]: [int(tag[1]) for tag in tags]}
    values = np.stack(slices, axis=axis)
    return _raw_data_array(values, dims, grid, variable, seconds, indices)


def read_3d_field(case: "Case", variable: str, time: float) -> xr.DataArray:
    """Read the raw 3D field of a variable at one output time.

    The file ``<variable>.<time>`` is read directly, without converting the
    run to NetCDF. The result has the dimensions and coordinates of
    ``<variable>.nc`` written by
    :func:`~microhh_processing_chain.binary_output.convert_3d_fields`,
    selected at ``time``, and keeps the precision of the run.

    Args:
        case: :class:`Case` with the output directory and namelist.
        variable: Variable name, e.g. ``"u"`` or ``"ch4"``.
        time: Output time [s].

    Returns:
        The field with dimensions ``(z, y, x)``. Staggered dimensions are named
        ``xh`` (``u``), ``yh`` (``v``) and ``zh`` (``w``).

    Raises:
        FileNotFoundError: If there is no field at ``time``.
        EOFError: If the file holds fewer values than the grid of the case.
    """
    grid = _open_grid(case)
    otime, seconds = _output_time(case, time)
    config = case.config["grid"]
    shape = (int(config["ktot"]), int(config["jtot"]), int(config["itot"]))

    reader = binary_output.BinaryReader(
        grid, case.directory / f"{variable}.{otime:07d}"
    )
    values = reader.read(int(np.prod(shape))).reshape(shape)
    dims = binary_output.field_dim_names(variable)
    return _raw_data_array(values, dims, grid, variable, seconds)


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
    datasets = dict(groups)
    # The soil group of MicroHH reuses the dimension name "z" for the soil levels,
    # which conflicts with the atmospheric "z" of the root group in a DataTree.
    if "/soil" in datasets:
        datasets["/soil"] = datasets["/soil"].rename({"z": "z_soil"})
    tree = xr.DataTree.from_dict(datasets)
    # from_dict() drops the link to the file, so that close() would leave it open
    for node in tree.subtree:
        if node.path in groups:
            node.set_close(groups[node.path].close)
    return tree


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
    "read_3d_field",
    "read_cross_section",
    "save_case_input",
    "statistics_file_paths",
]
