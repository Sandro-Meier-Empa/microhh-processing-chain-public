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
from microhh_processing_chain import emissions, io, sources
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

    dataset = post.PostProcessing(case).create_sources_dataset(lat=[1, 2], lon=[3, 4])
    np.testing.assert_allclose(dataset["diameter"], [DX, DX])
    np.testing.assert_allclose(dataset["strength"], [7200, 3600])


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
    dataset = post.PostProcessing(case).create_sources_dataset(lat=[1, 2], lon=[3, 4])
    np.testing.assert_allclose(dataset["diameter"], [8.0, 8.0])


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


def test_footprint_spreads_the_emission_over_cells(tmp_path: Path) -> None:
    case = _make_case(tmp_path)

    settings = emissions.create_3d_emission(
        case,
        ["a", "b", "c"],
        x0=[45.0, 40.0, 1.0],
        y0=[35.0, 30.0, 59.0],
        z0=[15.0, 25.0, 35.0],
        strengths=[1.0, 2.0, 3.0],
        footprint=[1, 2, 3],
    )

    ktot = _ktot(settings)
    assert ktot == 4
    expected = {
        "a": (1, [3], [4], 1.0),
        "b": (2, [2, 3], [3, 4], 2.0),
        "c": (3, [3, 4, 5], [0, 1, 2], 3.0),  # moved into the domain
    }
    for tracer, (level, rows, columns, strength) in expected.items():
        field = _read_field(case.directory / f"{tracer}_emission.0000000", ktot)
        k, j, i = np.nonzero(field)
        assert set(k) == {level}
        assert sorted(set(j)) == rows
        assert sorted(set(i)) == columns
        assert k.size == len(rows) * len(columns)
        assert np.ptp(field[k, j, i]) == pytest.approx(0.0)
        assert _emitted_mass(case, field) == pytest.approx(strength)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"footprint": [0]}, "1 or more"),
        ({"footprint": [1.5]}, "1 or more"),
        ({"footprint": [1, 2]}, "2 values for 1 sources"),
        ({"footprint": [7]}, "wider than the domain"),
        (
            {"footprint": [2], "sigma_x": [5.0], "sigma_y": [5.0], "sigma_z": [5.0]},
            "not both",
        ),
    ],
)
def test_invalid_footprint_raises(
    tmp_path: Path, options: dict[str, Any], match: str
) -> None:
    case = _make_case(tmp_path)

    with pytest.raises(ValueError, match=match):
        emissions.create_3d_emission(
            case, ["ch4"], [40.0], [30.0], [20.0], [1.0], **options
        )


def test_rows_without_emission_take_no_space(tmp_path: Path) -> None:
    field = np.zeros((4, 256, 4096), dtype=np.float32)
    field[2, 100, 7] = 3.0

    emissions._write_sparse(tmp_path / "field", field)

    stored = np.fromfile(tmp_path / "field", dtype=np.float32)
    np.testing.assert_array_equal(stored.reshape(field.shape), field)
    assert (tmp_path / "field").stat().st_blocks * 512 < 0.1 * field.nbytes
