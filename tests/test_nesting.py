"""Tests for nesting a run with open boundaries in a coarser run."""

from pathlib import Path

import numpy as np
import pytest

import microhh_processing_chain.initialisation as init
from microhh_processing_chain import nesting

ITOT, JTOT, KTOT = 12, 10, 2
DX = 20.0
BOX = nesting.Subdomain(xstart=40.0, ystart=60.0, xsize=120.0, ysize=80.0)


def _make_outer(tmp_path: Path, name: str = "test.outer") -> init.Case:
    """Create a dry outer case of 12 x 10 cells of 20 m, from 60 to 120 s."""
    directory = tmp_path / name
    directory.mkdir()
    (directory / "test.ini").write_text(
        "\n".join(
            [
                "[grid]",
                f"itot={ITOT}",
                f"jtot={JTOT}",
                f"ktot={KTOT}",
                f"xsize={ITOT * DX}",
                f"ysize={JTOT * DX}",
                "zsize=40",
                "[advec]",
                "cflmax=1.5",
                "[thermo]",
                "swthermo=dry",
                "[time]",
                "starttime=60",
                "endtime=120",
                "",
            ]
        )
    )
    return init.read_case(directory)


def _make_pair(tmp_path: Path, interval: int = 30) -> tuple[init.Case, init.Case]:
    """Create an outer case that writes boundary files, and its inner case."""
    outer = _make_outer(tmp_path)
    outer.modify_ini(nesting.outer_settings(outer, BOX, interval))
    inner = _make_outer(tmp_path, "test.inner")
    inner.modify_ini(nesting.outer_settings(inner, BOX, interval))
    inner.modify_ini(nesting.inner_settings(outer))
    return inner, outer


def _write_boundary_files(outer: init.Case, times: tuple[int, ...]) -> None:
    """Write boundary files of an inner run of 12 x 8 cells, with a 3-cell sponge."""
    for field in ("u", "v", "w", "th"):
        for edge in nesting.EDGES:
            depth = 7 if (field, edge) in (("u", "west"), ("v", "south")) else 6
            length = 8 + 6 if edge in ("west", "east") else 12 + 6
            for time in times:
                path = outer.directory / f"lbc_{field}_{edge}_out.{time:07d}"
                np.zeros(KTOT * depth * length, dtype=np.float32).tofile(path)


def _outer_coordinates(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return x and y of the outer grid points of a field [m]."""
    x = (np.arange(ITOT) + (0.0 if name == "u" else 0.5)) * DX
    y = (np.arange(JTOT) + (0.0 if name == "v" else 0.5)) * DX
    return x, y


def test_subdomain_edges_and_positions() -> None:
    assert (BOX.xend, BOX.yend) == (160.0, 140.0)
    assert BOX.to_inner(50.0, 100.0) == (10.0, 40.0)


def test_centred_box_lies_on_cell_edges(tmp_path: Path) -> None:
    outer = _make_outer(tmp_path)

    box = nesting.centre_subdomain(outer, xsize=100.0, ysize=80.0, grid_ratio=4)

    # (240 - 100) / 2 = 70 m is moved to the cell edge at 60 m
    assert box == nesting.Subdomain(60.0, 60.0, 100.0, 80.0, 4)


@pytest.mark.parametrize(
    ("box", "match"),
    [
        (nesting.Subdomain(50.0, 60.0, 120.0, 80.0), "not on a cell edge"),
        (nesting.Subdomain(40.0, 60.0, 110.0, 80.0), "not on a cell edge"),
        (nesting.Subdomain(20.0, 60.0, 120.0, 80.0), "inside the outer domain"),
        (nesting.Subdomain(40.0, 60.0, 120.0, 120.0), "inside the outer domain"),
        (nesting.Subdomain(40.0, 60.0, 120.0, 80.0, 0), "whole number"),
    ],
)
def test_box_that_does_not_fit_raises(
    tmp_path: Path, box: nesting.Subdomain, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        nesting.outer_settings(_make_outer(tmp_path), box, 30)


def test_interval_has_to_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="whole seconds"):
        nesting.outer_settings(_make_outer(tmp_path), BOX, 0)


def test_inner_settings_follow_the_outer_case(tmp_path: Path) -> None:
    inner, outer = _make_pair(tmp_path)

    assert nesting.read_subdomain(outer) == BOX
    config = init.read_case(inner.directory).config
    assert "subdomain" not in config.groups
    assert (config["grid"]["itot"], config["grid"]["jtot"]) == (12, 8)
    assert (config["grid"]["xsize"], config["grid"]["ysize"]) == (120.0, 80.0)
    assert config["grid"]["ktot"] == KTOT
    assert inner.config_bool("pres", "sw_openbc", False)
    lateral = config["boundary_lateral"]
    assert lateral["loadfreq"] == 30
    assert lateral["n_sponge"] == 3
    assert lateral["slist"] == "th"
    assert lateral["c_filter"] == pytest.approx(0.2)


def test_inner_settings_without_outflow_filter(tmp_path: Path) -> None:
    _, outer = _make_pair(tmp_path)

    lateral = nesting.inner_settings(outer, n_filter=0)["boundary_lateral"]

    assert "n_filter" not in lateral
    assert "c_filter" not in lateral


def test_inner_settings_need_boundary_output(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="writes no boundary files"):
        nesting.inner_settings(_make_outer(tmp_path))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_inner_state_is_exact_for_linear_fields(tmp_path: Path, dtype: type) -> None:
    inner, outer = _make_pair(tmp_path)
    level = np.arange(KTOT)[:, None, None]
    for name in ("u", "v", "w", "th"):
        x, y = _outer_coordinates(name)
        field = 1.0 + 0.5 * x + 0.25 * y[:, None] + 100.0 * level
        field.astype(dtype).tofile(outer.directory / f"{name}.0000060")
    x, y = _outer_coordinates("dudz_mo")
    surface = (x - 2.0 * y[:, None]).astype(dtype)
    surface.tofile(outer.directory / "dudz_mo.0000060")
    (outer.directory / "time.0000060").write_bytes(b"time")
    # None of these is a restart field
    for name in ("lbc_u_west_out", "ch4_emission", "th.xy.000.00001"):
        (outer.directory / f"{name}.0000060").write_bytes(b"other")

    written = nesting.write_inner_state(inner, outer, 60)

    assert {path.name for path in written} == {
        f"{name}.0000060" for name in ("u", "v", "w", "th", "dudz_mo")
    }
    assert (inner.directory / "time.0000060").read_bytes() == b"time"
    assert not (inner.directory / "th.xy.000.00001.0000060").exists()
    for name in ("u", "v", "w", "th"):
        x = 40.0 + (np.arange(12) + (0.0 if name == "u" else 0.5)) * 10.0
        y = 60.0 + (np.arange(8) + (0.0 if name == "v" else 0.5)) * 10.0
        expected = 1.0 + 0.5 * x + 0.25 * y[:, None] + 100.0 * level
        stored = np.fromfile(inner.directory / f"{name}.0000060", dtype=dtype)
        np.testing.assert_allclose(stored.reshape(KTOT, 8, 12), expected, rtol=1e-6)


def test_inner_state_at_start_of_the_outer_run_raises(tmp_path: Path) -> None:
    inner, outer = _make_pair(tmp_path)

    with pytest.raises(ValueError, match="after 0 s"):
        nesting.write_inner_state(inner, outer, 0)
    with pytest.raises(ValueError, match="start time of the inner run"):
        nesting.write_inner_state(inner, outer, 90)


def test_inner_state_needs_a_complete_restart(tmp_path: Path) -> None:
    inner, outer = _make_pair(tmp_path)

    with pytest.raises(FileNotFoundError, match="no restart at 60 s"):
        nesting.write_inner_state(inner, outer, 60)

    np.zeros(ITOT * JTOT * KTOT).tofile(outer.directory / "u.0000060")
    np.zeros(7).tofile(outer.directory / "th.0000060")
    with pytest.raises(ValueError, match="does not hold a field"):
        nesting.write_inner_state(inner, outer, 60)


def test_inner_state_needs_the_same_vertical_grid(tmp_path: Path) -> None:
    inner, outer = _make_pair(tmp_path)
    inner.modify_ini({"grid": {"ktot": 4}})

    with pytest.raises(ValueError, match="ktot"):
        nesting.write_inner_state(inner, outer, 60)


def test_boundary_files_are_linked(tmp_path: Path) -> None:
    inner, outer = _make_pair(tmp_path)
    _write_boundary_files(outer, (30, 60, 90, 120, 150))

    # 4 fields on 4 edges at 60, 90 and 120 s
    assert nesting.link_boundary_files(inner, outer) == 48

    links = sorted(path.name for path in inner.directory.glob("lbc_*"))
    assert len(links) == 48
    assert "lbc_th_north.0000120" in links
    link = inner.directory / "lbc_u_west.0000060"
    assert link.samefile(outer.directory / "lbc_u_west_out.0000060")
    # A second call, after an extension of the runs, only adds files.
    inner.modify_ini({"time": {"endtime": 150}})
    assert nesting.link_boundary_files(inner, outer) == 64


def test_incomplete_boundary_files_are_not_linked(tmp_path: Path) -> None:
    inner, outer = _make_pair(tmp_path)
    _write_boundary_files(outer, (60, 90, 120))
    (outer.directory / "lbc_v_south_out.0000120").write_bytes(b"short")
    (outer.directory / "lbc_w_east_out.0000090").unlink()

    assert nesting.find_missing_boundary_files(inner, outer) == [
        "lbc_w_east_out.0000090",
        "lbc_v_south_out.0000120",
    ]
    with pytest.raises(FileNotFoundError, match="2 boundary files"):
        nesting.link_boundary_files(inner, outer)
    assert not list(inner.directory.glob("lbc_*"))


def test_other_boundary_file_is_not_replaced(tmp_path: Path) -> None:
    inner, outer = _make_pair(tmp_path)
    _write_boundary_files(outer, (60, 90, 120))
    (inner.directory / "lbc_u_west.0000060").write_bytes(b"mine")

    with pytest.raises(FileExistsError, match="not a link"):
        nesting.link_boundary_files(inner, outer)

    assert (inner.directory / "lbc_u_west.0000060").read_bytes() == b"mine"
