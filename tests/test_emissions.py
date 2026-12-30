"""Tests for building MicroHH 3D emission input and post-processing it."""

import logging
from pathlib import Path
from typing import Any, Optional

import cscs
import microhhpy
import numpy as np
import pytest
import xarray as xr

import microhh_processing_chain.initialisation as init
from microhh_processing_chain import convert_output, emissions, io, sources
from microhh_processing_chain import postprocessing as post
from microhh_processing_chain import preprocessing as pre
from microhh_processing_chain.namelist import Namelist

ITOT, JTOT, KTOT = 8, 6, 10
XSIZE, YSIZE, ZSIZE = 80.0, 60.0, 100.0
DX, DY = XSIZE / ITOT, YSIZE / JTOT


def _make_case(
    tmp_path: Path,
    thermo: Optional[list[str]] = None,
    source: Optional[list[str]] = None,
    z: Optional[np.ndarray] = None,
) -> init.Case:
    """Create a case with an INI file and a case_input.nc holding z and th."""
    case_directory = tmp_path / "test.emission"
    case_directory.mkdir(parents=True)
    thermo = thermo or ["swthermo=dry", "swbasestate=anelastic", "pbot=100000"]
    source = source or [
        "swsource=gaussian",
        "sourcelist=ch4",
        "source_x0=40",
        "source_y0=30",
        "source_z0=20",
        "sigma_x=5",
        "sigma_y=5",
        "sigma_z=5",
        "strength=1",
        "swvmr=0",
    ]
    lines = [
        "[grid]",
        f"itot={ITOT}",
        f"jtot={JTOT}",
        f"ktot={KTOT}",
        f"xsize={XSIZE}",
        f"ysize={YSIZE}",
        f"zsize={ZSIZE}",
        "",
        "[time]",
        "starttime=0",
        "endtime=600",
        "savetime=300",
        "",
        "[thermo]",
        *thermo,
        "",
        "[source]",
        *source,
        "",
    ]
    (case_directory / "test.ini").write_text("\n".join(lines))

    if z is None:
        z = (np.arange(KTOT) + 0.5) * ZSIZE / KTOT
    tree = xr.DataTree.from_dict(
        {
            "/": xr.Dataset({"z": ("z", z)}),
            "/init": xr.Dataset({"th": ("z", 290.0 + 0.003 * z)}),
        }
    )
    tree.to_netcdf(case_directory / "test_input.nc")
    return init.read_case(case_directory)


def _emitted_mass(case: init.Case, field: np.ndarray) -> float:
    """Return the mass emitted per second by an emission field [kg s-1]."""
    z = io.open_initial_cond(case)["/z"].values
    grid = microhhpy.spatial.calc_vertical_grid_2nd(z, ZSIZE)
    nlev = field.shape[0]
    rho = emissions.reference_density(case)[:nlev]
    dz = np.asarray(grid["dz"])[:nlev]
    return float(np.sum(field * (rho * dz)[:, None, None]) * DX * DY)


def _ktot(settings: dict[str, dict[str, object]]) -> int:
    """Return the number of emission levels from the source settings."""
    ktot = settings["source"]["ktot"]
    assert isinstance(ktot, int)
    return ktot


def _read_field(path: Path, ktot: int, dtype: type = np.float64) -> np.ndarray:
    return np.fromfile(path, dtype=dtype).reshape(ktot, JTOT, ITOT)


def _as_3d(case: init.Case, settings: dict[str, dict[str, object]]) -> init.Case:
    """Switch a case to the 3D sources returned by create_3d_emission."""
    case.modify_ini(settings)
    return case


def _release(start: int, end: int, strength: float = 2.0) -> xr.Dataset:
    """Return a strength profile on a 60 s grid, on between start and end."""
    time_sec = np.arange(0, 601, 60)
    profile = np.where((time_sec >= start) & (time_sec <= end), strength, 0.0)
    return xr.Dataset(
        {
            "strength": (["source", "time"], profile[None, :], {"unit": "kg/s"}),
            "time_sec": (["time"], time_sec),
        },
        coords={"source": [0]},
    )


def test_gaussian_source_emits_its_strength(tmp_path: Path) -> None:
    case = _make_case(tmp_path)

    settings = emissions.create_3d_emission(
        case, ["ch4"], [40.0], [30.0], [20.0], [2.0], [5.0], [5.0], [5.0]
    )

    source = settings["source"]
    assert source["swsource"] == "3d"
    assert source["sourcelist"] == ["ch4"]
    assert source["swtimedep"] is False
    assert source["loadtime"] is None
    assert source["source_x0"] is None
    assert source["strength"] is None
    ktot = _ktot(settings)
    # The blob is clipped at z0 + 4 sigma_z = 40 m, below the 4th level.
    assert ktot == 4
    files = sorted(path.name for path in case.directory.glob("ch4_emission.*"))
    assert files == ["ch4_emission.0000000"]
    field = _read_field(case.directory / files[0], ktot)
    assert _emitted_mass(case, field) == pytest.approx(2.0, rel=1e-10)


def test_gaussian_sigma_is_sqrt2_standard_deviations(tmp_path: Path) -> None:
    """The blob is exp(-(x / sigma)^2), without a factor 1/2, as in MicroHH."""
    case = _make_case(tmp_path)

    # Centred on the cell at 45 m (x), 35 m (y) and 25 m (z).
    settings = emissions.create_3d_emission(
        case, ["ch4"], [45.0], [35.0], [25.0], [1.0], [DX], [2 * DY], [5.0]
    )

    field = _read_field(case.directory / "ch4_emission.0000000", _ktot(settings))
    centre = field[2, 3, 4]
    assert field[2, 3, 5] / centre == pytest.approx(np.exp(-1.0))
    assert field[2, 4, 4] / centre == pytest.approx(np.exp(-0.25))


def test_point_source_fills_a_single_cell(tmp_path: Path) -> None:
    case = _make_case(tmp_path)

    settings = emissions.create_3d_emission(
        case, ["ch4"], [41.0], [29.0], [24.0], [3.0]
    )

    ktot = _ktot(settings)
    field = _read_field(case.directory / "ch4_emission.0000000", ktot)
    assert np.count_nonzero(field) == 1
    # Cell centres are at 45 m (x), 25 m (y) and 25 m (z).
    assert field[2, 2, 4] > 0
    assert _emitted_mass(case, field) == pytest.approx(3.0, rel=1e-12)


def test_sources_of_one_tracer_share_its_field(tmp_path: Path) -> None:
    case = _make_case(tmp_path)

    settings = emissions.create_3d_emission(
        case, ["ch4", "ch4"], [20.0, 60.0], [30.0, 30.0], [20.0, 20.0], [1.0, 4.0]
    )

    assert settings["source"]["sourcelist"] == ["ch4"]
    field = _read_field(case.directory / "ch4_emission.0000000", _ktot(settings))
    assert _emitted_mass(case, field) == pytest.approx(5.0, rel=1e-12)


def test_release_writes_load_times_and_links_identical_fields(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case = _make_case(tmp_path)

    with caplog.at_level(logging.WARNING, logger="microhh_processing_chain.emissions"):
        settings = emissions.create_3d_emission(
            case, ["ch4"], [40.0], [30.0], [20.0], _release(120, 360), loadtime=60
        )

    assert settings["source"]["swtimedep"] is True
    assert settings["source"]["loadtime"] == 60
    paths = sorted(case.directory.glob("ch4_emission.*"))
    assert [path.name for path in paths] == [
        f"ch4_emission.{t:07d}" for t in range(0, 601, 60)
    ]
    # Off before, on during and off after the release: two distinct fields.
    assert len({path.stat().st_ino for path in paths}) == 2
    assert paths[0].samefile(paths[-1])
    assert paths[2].samefile(paths[6])
    # The 60 s profile is resolved by the 60 s load times.
    assert not caplog.records

    meta = xr.open_dataset(sources.source_3d_file_path(case))
    np.testing.assert_array_equal(meta["time_source"], np.arange(0, 601, 60))
    np.testing.assert_allclose(meta["strength"][0], _release(120, 360)["strength"][0])
    assert meta["strength"].attrs["units"] == "kg s-1"
    meta.close()


def test_release_shorter_than_loadtime_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case = _make_case(tmp_path)

    with caplog.at_level(logging.WARNING, logger="microhh_processing_chain.emissions"):
        emissions.create_3d_emission(
            case, ["ch4"], [40.0], [30.0], [20.0], _release(120, 240), loadtime=300
        )

    assert any("interpolates the strength" in r.message for r in caplog.records)


def test_changing_strength_needs_loadtime(tmp_path: Path) -> None:
    case = _make_case(tmp_path)

    with pytest.raises(ValueError, match="loadtime"):
        emissions.create_3d_emission(
            case, ["ch4"], [40.0], [30.0], [20.0], _release(120, 360)
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"x0": [40.0, 50.0]}, "'x0' has 2 values"),
        ({"x0": [90.0]}, "outside the domain"),
        ({"sigma_x": [5.0]}, "sigma_x, sigma_y and sigma_z"),
        (
            {
                "strengths": _release(0, 600).assign(
                    strength=lambda d: d.strength.assign_attrs(unit="kg/h")
                )
            },
            "kg s-1",
        ),
    ],
)
def test_invalid_input_raises(
    tmp_path: Path, kwargs: dict[str, Any], match: str
) -> None:
    case = _make_case(tmp_path)
    arguments: dict[str, Any] = {
        "tracers": ["ch4"],
        "x0": [40.0],
        "y0": [30.0],
        "z0": [20.0],
        "strengths": [1.0],
        **kwargs,
    }

    with pytest.raises(ValueError, match=match):
        emissions.create_3d_emission(case, **arguments)


def test_existing_output_needs_overwrite(tmp_path: Path) -> None:
    case = _make_case(tmp_path)
    emissions.create_3d_emission(
        case, ["ch4"], [40.0], [30.0], [20.0], _release(120, 360), loadtime=60
    )
    off = case.directory / "ch4_emission.0000000"
    before = off.read_bytes()

    with pytest.raises(FileExistsError, match="overwrite"):
        emissions.create_3d_emission(case, ["ch4"], [40.0], [30.0], [20.0], [1.0])

    emissions.create_3d_emission(
        case, ["ch4"], [40.0], [30.0], [20.0], [5.0], overwrite=True
    )
    # Only the constant field is left, and replacing linked files did not
    # write through to the other links.
    assert sorted(p.name for p in case.directory.glob("ch4_emission.*")) == [
        "ch4_emission.0000000"
    ]
    assert off.read_bytes() != before


def test_reference_density_follows_the_base_state(tmp_path: Path) -> None:
    dry = _make_case(tmp_path / "dry")
    boussinesq = _make_case(
        tmp_path / "boussinesq", thermo=["swthermo=dry", "swbasestate=boussinesq"]
    )

    rho = emissions.reference_density(dry)
    assert rho.shape == (KTOT,)
    assert np.all(np.diff(rho) < 0)
    assert rho[0] == pytest.approx(1.2, rel=0.03)
    np.testing.assert_array_equal(emissions.reference_density(boussinesq), 1.0)


def test_post_processing_reads_3d_sources(tmp_path: Path) -> None:
    case = _make_case(tmp_path)
    case.modify_ini(
        emissions.create_3d_emission(
            case,
            ["ch4", "co2"],
            [40.0, 20.0],
            [30.0, 30.0],
            [20.0, 30.0],
            xr.concat(
                [_release(120, 360, 2.0), _release(0, 600, 1.0)],
                dim="source",
                data_vars="minimal",
            ),
            loadtime=60,
        )
    )

    assert sources.is_3d_source(case)
    parameters = sources.source_parameters(case)
    assert parameters["sourcelist"].values.tolist() == ["ch4", "co2"]
    np.testing.assert_array_equal(parameters["source_z0"], [20.0, 30.0])
    assert np.all(np.isnan(parameters["sigma_x"]))
    assert not parameters["swvmr"].any()

    np.testing.assert_allclose(
        sources.get_source_strength(case, "kg/s", time_s=150.0), [2.0, 1.0]
    )
    np.testing.assert_allclose(sources.get_source_strength(case, "kg/h"), [7200, 3600])
    # Ramps of one load time: 60 s at 1 kg s-1 + 240 s at 2 kg s-1 + 60 s at 1 kg s-1.
    np.testing.assert_allclose(
        sources.emitted_mass_3d(case, np.array([0.0, 600.0])), [[0, 600], [0, 600]]
    )

    dataset = sources.source_table(case)
    assert dataset["cells_x"].values.tolist() == [1, 1]
    # The release of the first source is kept at the load times of MicroHH.
    assert dataset["emission_rate"].dims == ("source", "time_source")
    rate = dataset["emission_rate"].sel(source=0)
    assert float(rate.interp(time_source=150.0)) == pytest.approx(2.0)
    assert float(rate.isel(time_source=0)) == 0.0
    assert dataset["tracer"].values.tolist() == ["ch4", "co2"]
    assert convert_output.write_sources_file(case) == []
    with xr.open_dataset(sources.sources_file_path(case)) as stored:
        assert stored.attrs["source_file"] == "test_source_3d.nc"
        assert stored.attrs["input_file"] == "test_input.nc"


def test_source_parameters_broadcast_gaussian_settings(tmp_path: Path) -> None:
    case = _make_case(
        tmp_path,
        source=[
            "swsource=gaussian",
            "sourcelist=ch4,co2",
            "source_x0=10,20",
            "source_y0=30",
            "source_z0=5,6",
            "sigma_x=1",
            "sigma_y=2",
            "sigma_z=3",
            "strength=1,2",
            "swvmr=0",
        ],
    )

    parameters = sources.source_parameters(case)

    assert not sources.is_3d_source(case)
    np.testing.assert_array_equal(parameters["source_y0"], [30.0, 30.0])
    np.testing.assert_array_equal(parameters["line_x"], [0.0, 0.0])
    np.testing.assert_array_equal(parameters["sigma_y"], [2.0, 2.0])


def test_sources_file_holds_all_source_information(tmp_path: Path) -> None:
    case = _make_case(
        tmp_path,
        source=[
            "swsource=gaussian",
            "sourcelist=ch4,ch4,co2",
            "source_x0=10,20,30",
            "source_y0=30",
            "source_z0=5,6,7",
            "sigma_x=1",
            "sigma_y=2",
            "sigma_z=3",
            "line_x=0,0,12",
            "strength=1,2,0.5",
            "swvmr=0,0,1",
        ],
    )

    assert convert_output.write_sources_file(case) == []

    assert not list(case.directory.glob(".*.part"))
    with xr.open_dataset(sources.sources_file_path(case)) as stored:
        dataset = stored.load()
    xr.testing.assert_equal(dataset, sources.source_table(case))
    assert dataset["source"].values.tolist() == [0, 1, 2]
    # Two sources emit ch4; both are listed.
    assert dataset["tracer"].values.tolist() == ["ch4", "ch4", "co2"]
    assert dataset["line_x"].values.tolist() == [0.0, 0.0, 12.0]
    assert dataset["swvmr"].values.tolist() == [0, 0, 1]
    np.testing.assert_allclose(dataset["emission_rate"], [1.0, 2.0, 0.5 * 44.01])
    assert dataset["emission_rate"].attrs["units"] == "kg s-1"
    assert dataset["source_x0"].attrs["description"] == "x position in MicroHH grid"
    assert dataset["source_z0"].attrs["description"] == "z position in MicroHH grid"
    # The reader of ddeq adds these.
    assert not {"label", "diameter", "strength", "lat", "lon"} & set(dataset)
    assert dataset.attrs["case_id"] == "test.emission"
    assert dataset.attrs["output_type"] == "sources"
    assert dataset.attrs["sources_file"] == "test_sources.nc"
    # ddeq needs the grid spacing for the extent of sources without sigma.
    assert (dataset.attrs["dx"], dataset.attrs["dy"]) == (DX, DY)


def _make_preprocessing(case: init.Case, tmp_path: Path) -> pre.PreProcessing:
    executable = tmp_path / "microhh"
    executable.write_bytes(b"")
    setup = cscs.AlpsSetup(
        cluster="eiger", processor="cpu", account="test", partition="normal"
    )
    return pre.PreProcessing(
        case, setup, microhh_executable_path=executable, binary_precision=np.float32
    )


def test_preprocessing_writes_single_precision_and_updates_ini(tmp_path: Path) -> None:
    case = _make_case(tmp_path)
    pre_processing = _make_preprocessing(case, tmp_path)

    pre_processing.create_3d_emission(
        ["ch4"], [40.0], [30.0], [20.0], _release(120, 360), [5.0], [5.0], [5.0], 60
    )

    on_disk = Namelist(case.ini_file_path)["source"]
    assert on_disk["swsource"] == "3d"
    assert on_disk["sourcelist"] == "ch4"
    assert on_disk["ktot"] == 4
    assert on_disk["swtimedep"] == 1
    assert on_disk["loadtime"] == 60
    assert "source_x0" not in on_disk
    assert "strength" not in on_disk

    paths = sorted(case.directory.glob("ch4_emission.*"))
    inodes = [path.stat().st_ino for path in paths]
    assert paths[0].stat().st_size == 4 * ITOT * JTOT * 4
    # The emission files are complete and need no precision conversion, so
    # their hard links survive.
    pre_processing._check_3d_source_files()
    pre_processing._ensure_input_file_precision()
    assert [path.stat().st_ino for path in paths] == inodes


def test_mass_budget_of_a_restarted_run(tmp_path: Path) -> None:
    """A release leg from t0 > 0 is compared with the mass emitted since t0."""
    case = _make_case(tmp_path)
    t0, t_end, savetime = 3600, 4200, 300
    case.modify_ini({"time": {"starttime": t0, "endtime": t_end, "savetime": savetime}})
    case.modify_ini(
        emissions.create_3d_emission(
            case, ["ch4"], [45.0], [35.0], [25.0], [2.0], dtype=np.float32
        )
    )
    directory = Path(case.directory)

    # grid.0000000 in single precision, statistics with rhoref and zh
    z = (np.arange(KTOT) + 0.5) * ZSIZE / KTOT
    zh = np.arange(KTOT + 1) * ZSIZE / KTOT
    x = (np.arange(ITOT) + 0.5) * DX
    y = (np.arange(JTOT) + 0.5) * DY
    grid = [x, x - DX / 2, y, y - DY / 2, z, zh[:-1]]
    np.concatenate(grid).astype(np.float32).tofile(directory / "grid.0000000")
    rho = emissions.reference_density(case)
    xr.DataTree.from_dict(
        {
            "/": xr.Dataset(coords={"z": z, "zh": zh}),
            "/default": xr.Dataset({"rhoref": ("z", rho)}),
        }
    ).to_netcdf(case.statistics_file_path)

    # tracer fields that hold exactly the mass emitted since t0, spread over a column
    times = np.arange(t0, t_end + 1, savetime)
    layer_mass = rho * np.diff(zh) * DX * DY
    fields = []
    for t in times:
        field = np.zeros((KTOT, JTOT, ITOT), dtype=np.float32)
        field[:5, 3, 4] = 2.0 * (t - t0) / 5 / layer_mass[:5]
        field.tofile(directory / f"ch4.{t:07d}")
        fields.append(field)
    xr.Dataset(
        {"ch4": (("time", "z", "y", "x"), np.array(fields))},
        coords={"time": times, "z": z, "y": y, "x": x},
    ).to_netcdf(directory / "ch4.nc")

    processing = post.PostProcessing(case)
    for method in ("binary", "netcdf"):
        budget = processing.calculate_mass_budget(read_method=method)
        np.testing.assert_array_equal(budget["time"], times)
        np.testing.assert_allclose(budget["prescribed_ch4_mass"], 2.0 * (times - t0))
        np.testing.assert_allclose(
            budget["simulated_ch4_mass"], 2.0 * (times - t0), rtol=1e-6
        )


def _stretched_levels() -> tuple[np.ndarray, np.ndarray]:
    """Return full levels and the edges MicroHH puts halfway between them [m]."""
    z = ZSIZE * (np.arange(KTOT) + 0.5) ** 1.5 / KTOT**1.5
    return z, np.concatenate([[0.0], 0.5 * (z[1:] + z[:-1]), [ZSIZE]])


@pytest.mark.parametrize(
    ("cells", "columns", "rows", "levels"),
    [
        ((1, 1, 1), [4], [3], [2]),
        ((2, 2, 1), [3, 4], [2, 3], [2]),
        ((2, 1, 1), [3, 4], [3], [2]),
        ((1, 5, 1), [4], [1, 2, 3, 4, 5], [2]),
        ((1, 2, 3), [4], [2, 3], [1, 2, 3]),
        ((2, 2, 3), [3, 4], [2, 3], [1, 2, 3]),
    ],
)
def test_box_of_cells_emits_its_strength_uniformly(
    tmp_path: Path,
    cells: tuple[int, int, int],
    columns: list[int],
    rows: list[int],
    levels: list[int],
) -> None:
    z, edges = _stretched_levels()
    case = _make_case(tmp_path, z=z)
    # On a cell edge for an even number of cells, in a cell centre for an odd one.
    x0 = columns[0] * DX + 0.5 * cells[0] * DX
    y0 = rows[0] * DY + 0.5 * cells[1] * DY

    settings = emissions.create_3d_emission(
        case, ["ch4"], [x0], [y0], [z[2]], [2.0], cells=[cells]
    )

    ktot = _ktot(settings)
    assert ktot == levels[-1] + 1
    field = _read_field(case.directory / "ch4_emission.0000000", ktot)
    expected = np.zeros(field.shape, dtype=bool)
    expected[np.ix_(levels, rows, columns)] = True
    np.testing.assert_array_equal(field > 0, expected)

    # Emission per volume [kg m-3 s-1]: the same in every cell, thick or thin.
    rho = emissions.reference_density(case)[:ktot, None, None]
    per_volume = (field * rho)[expected]
    volume = np.prod(cells[:2]) * DX * DY * (edges[levels[-1] + 1] - edges[levels[0]])
    np.testing.assert_allclose(per_volume, 2.0 / volume)
    dz = np.diff(edges)[:ktot, None, None]
    assert np.sum(field * rho * dz) * DX * DY == pytest.approx(2.0, rel=1e-12)

    # The files describe the box that emits.
    table = sources.source_table(_as_3d(case, settings))
    assert [int(table[f"cells_{axis}"][0]) for axis in "xyz"] == list(cells)
    np.testing.assert_allclose(
        table["bounds_x"][0], [columns[0] * DX, (columns[-1] + 1) * DX]
    )
    np.testing.assert_allclose(
        table["bounds_y"][0], [rows[0] * DY, (rows[-1] + 1) * DY]
    )
    np.testing.assert_allclose(
        table["bounds_z"][0], [edges[levels[0]], edges[levels[-1] + 1]]
    )
    assert table["bounds_z"].attrs["units"] == "m"


def test_box_at_the_ground_and_at_a_corner_is_moved_into_the_domain(
    tmp_path: Path,
) -> None:
    case = _make_case(tmp_path)
    settings = emissions.create_3d_emission(
        case,
        ["a", "b"],
        x0=[1.0, XSIZE],
        y0=[YSIZE - 1.0, 0.0],
        z0=[1.0, ZSIZE],
        strengths=[3.0, 1.0],
        cells=[(3, 3, 3), (2, 1, 2)],
    )

    table = sources.source_table(_as_3d(case, settings))

    dz = ZSIZE / KTOT
    assert table["bounds_x"].values.tolist() == [[0, 3 * DX], [XSIZE - 2 * DX, XSIZE]]
    assert table["bounds_y"].values.tolist() == [[YSIZE - 3 * DY, YSIZE], [0, DY]]
    np.testing.assert_allclose(
        table["bounds_z"], [[0, 3 * dz], [ZSIZE - 2 * dz, ZSIZE]]
    )
    # The given position is kept next to the bounds.
    assert table["source_x0"].values.tolist() == [1.0, XSIZE]
    # The fields of all tracers reach up to the highest box.
    assert _ktot(settings) == KTOT
    for tracer, strength in (("a", 3.0), ("b", 1.0)):
        field = _read_field(case.directory / f"{tracer}_emission.0000000", KTOT)
        assert _emitted_mass(case, field) == pytest.approx(strength)


def test_boxes_of_one_tracer_add_up(tmp_path: Path) -> None:
    case = _make_case(tmp_path)
    settings = emissions.create_3d_emission(
        case,
        ["ch4", "ch4"],
        x0=[25.0, 25.0],
        y0=[25.0, 25.0],
        z0=[25.0, 25.0],
        strengths=[1.0, 4.0],
        cells=[(1, 1, 1), (3, 1, 1)],
    )
    field = _read_field(case.directory / "ch4_emission.0000000", _ktot(settings))
    assert np.count_nonzero(field) == 3
    assert _emitted_mass(case, field) == pytest.approx(5.0)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"cells": [(0, 1, 1)]}, "1 or more"),
        ({"cells": [(1.5, 1, 1)]}, "1 or more"),
        ({"cells": [(float("nan"), 1, 1)]}, "1 or more"),
        ({"cells": [2]}, "x, y and z of every source"),
        ({"cells": [(2, 2)]}, "x, y and z of every source"),
        ({"cells": [(1, 1, 1), (2, 2, 1)]}, "x, y and z of every source"),
        ({"cells": [(1, 1, 1), (2, 2)]}, "x, y and z of every source"),
        ({"cells": [(ITOT + 1, 1, 1)]}, "cells in x is larger than the grid"),
        ({"cells": [(1, JTOT + 1, 1)]}, "cells in y is larger than the grid"),
        ({"cells": [(1, 1, KTOT + 1)]}, "cells in z is larger than the grid"),
        (
            {
                "cells": [(2, 2, 1)],
                "sigma_x": [5.0],
                "sigma_y": [5.0],
                "sigma_z": [5.0],
            },
            "not both",
        ),
    ],
)
def test_invalid_cells_raise(
    tmp_path: Path, options: dict[str, Any], match: str
) -> None:
    case = _make_case(tmp_path)
    emissions.create_3d_emission(case, ["ch4"], [40.0], [30.0], [20.0], [1.0])
    before = sorted(path.name for path in case.directory.iterdir())

    with pytest.raises(ValueError, match=match):
        emissions.create_3d_emission(
            case, ["ch4"], [40.0], [30.0], [20.0], [1.0], overwrite=True, **options
        )
    # Invalid input does not remove the existing files.
    assert sorted(path.name for path in case.directory.iterdir()) == before


@pytest.mark.parametrize(
    "options",
    [
        {"cells": [(2, 1, 3), (1, 1, 1)]},
        {"sigma_x": [5.0, 6.0], "sigma_y": [5.0, 6.0], "sigma_z": [5.0, 6.0]},
    ],
)
def test_source_metadata_can_be_written_alone(
    tmp_path: Path, options: dict[str, Any]
) -> None:
    case = _make_case(tmp_path)
    releases = xr.concat(
        [_release(120, 360, 2.0), _release(0, 600, 1.0)],
        dim="source",
        data_vars="minimal",
    )
    position = ([40.0, 20.0], [30.0, 30.0], [20.0, 30.0])
    path = emissions.write_source_metadata(
        case, ["a", "b"], *position, releases, loadtime=60, **options
    )
    assert path == sources.source_3d_file_path(case)
    assert not list(case.directory.glob("*_emission.*"))
    with xr.open_dataset(path) as stored:
        alone = stored.load()

    with pytest.raises(FileExistsError, match="overwrite=True"):
        emissions.write_source_metadata(
            case, ["a", "b"], *position, releases, loadtime=60, **options
        )
    emissions.create_3d_emission(
        case, ["a", "b"], *position, releases, loadtime=60, overwrite=True, **options
    )
    with xr.open_dataset(path) as stored:
        xr.testing.assert_identical(stored.load(), alone)

    # Only the metadata file is replaced.
    fields = sorted(case.directory.glob("*_emission.*"))
    emissions.write_source_metadata(
        case, ["a", "b"], *position, releases, loadtime=60, overwrite=True, **options
    )
    assert sorted(case.directory.glob("*_emission.*")) == fields


def test_rows_without_emission_take_no_space(tmp_path: Path) -> None:
    field = np.zeros((4, 256, 4096), dtype=np.float32)
    field[2, 100, 7] = 3.0

    emissions._write_sparse(tmp_path / "field", field)

    stored = np.fromfile(tmp_path / "field", dtype=np.float32)
    np.testing.assert_array_equal(stored.reshape(field.shape), field)
    assert (tmp_path / "field").stat().st_blocks * 512 < 0.1 * field.nbytes


def test_sources_file_of_3d_sources_on_boxes_of_cells(tmp_path: Path) -> None:
    """Constant 3D sources: one rate per source, and the box as extent."""
    case = _make_case(tmp_path)
    case.modify_ini(
        emissions.create_3d_emission(
            case,
            ["a", "b", "c"],
            x0=[45.0, 40.0, 1.0],
            y0=[35.0, 30.0, 59.0],
            z0=[15.0, 25.0, 35.0],
            strengths=[1.0, 2.0, 3.0],
            cells=[(1, 1, 1), (2, 2, 3), (1, 5, 1)],
        )
    )

    dataset = sources.source_table(case)

    assert dataset["tracer"].values.tolist() == ["a", "b", "c"]
    assert dataset["emission_rate"].dims == ("source",)
    assert dataset["emission_rate"].values.tolist() == [1.0, 2.0, 3.0]
    assert dataset["cells_x"].values.tolist() == [1, 2, 1]
    assert dataset["cells_y"].values.tolist() == [1, 2, 5]
    assert dataset["cells_z"].values.tolist() == [1, 3, 1]
    assert dataset["bounds_x"].dims == ("source", "bounds")
    assert np.all(np.isnan(dataset["sigma_x"]))
    assert dataset["swvmr"].values.tolist() == [0, 0, 0]
    assert dataset["line_x"].values.tolist() == [0.0, 0.0, 0.0]
    assert "time_source" not in dataset.dims

    # The conversion writes the same table next to the converted output.
    assert convert_output.write_sources_file(case) == []
    with xr.open_dataset(sources.sources_file_path(case)) as stored:
        xr.testing.assert_equal(stored.load(), dataset)


def test_source_table_reads_3d_metadata_without_cells(tmp_path: Path) -> None:
    """Metadata files written before the cells were stored are still read."""
    case = _make_case(tmp_path)
    case.modify_ini(
        emissions.create_3d_emission(case, ["ch4"], [41.0], [29.0], [24.0], [3.0])
    )
    path = sources.source_3d_file_path(case)
    with xr.open_dataset(path) as meta:
        loaded = meta.load()
        older = loaded.drop_vars(
            [f"{key}_{axis}" for key in ("cells", "bounds") for axis in "xyz"]
        )
    older.to_netcdf(path)

    dataset = sources.source_table(case)

    # The number of cells is not known, and none is assumed.
    assert "cells_x" not in dataset
    assert "bounds_x" not in dataset
    assert np.all(np.isnan(dataset["sigma_x"]))
    assert dataset["emission_rate"].values.tolist() == [3.0]


def test_3d_sources_with_sigma_have_no_cells(tmp_path: Path) -> None:
    case = _make_case(tmp_path)
    case.modify_ini(
        emissions.create_3d_emission(
            case, ["ch4"], [40.0], [30.0], [20.0], [2.0], [5.0], [6.0], [5.0]
        )
    )

    dataset = sources.source_table(case)

    assert "cells_x" not in dataset
    assert "bounds_x" not in dataset
    assert dataset["sigma_y"].values.tolist() == [6.0]
