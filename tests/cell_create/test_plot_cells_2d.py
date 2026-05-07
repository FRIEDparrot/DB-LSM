import inspect
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import pytest

from cellgen.cells.data import strut_data_2d


THICKNESS = 0.1


def _assert_cell_bounds(points: np.ndarray, grid: np.ndarray) -> None:
    assert points.ndim == 2 and points.shape[1] == 2, "Points must be 2D coordinates."
    assert grid.ndim == 2 and grid.shape[1] == 2, "Grid must be 2D indices."
    used = np.sort(np.unique(grid.reshape(-1)))
    assert np.array_equal(used, np.arange(len(points))), "Grid indices must cover all points."
    assert np.all(points >= -1e-12) and np.all(points <= 1 + 1e-12), "Points must be in [0, 1]."


def _plot_cell(ax, points: np.ndarray, grid: np.ndarray) -> None:
    segments = np.stack([points[grid[:, 0]], points[grid[:, 1]]], axis=1)
    collection = LineCollection(segments, linewidths=THICKNESS, colors="black", clip_on=False)
    ax.add_collection(collection)
    ax.scatter(points[:, 0], points[:, 1], s=10, color="tab:blue", clip_on=False)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)


def _get_all_2d_cells():
    cells = []
    for name, func in inspect.getmembers(strut_data_2d, inspect.isfunction):
        if name.startswith("get_") and name.endswith("_2d"):
            cells.append((name, func))
    return sorted(cells, key=lambda item: item[0])


def test_plot_all_2d_cells():
    cells = _get_all_2d_cells()
    assert cells, "No 2D cell generators were found."

    cols = 3
    rows = int(np.ceil(len(cells) / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4 * cols, 4 * rows),
        dpi=120,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes).reshape(-1)

    for ax, (name, func) in zip(axes, cells):
        points, grid = func()
        _assert_cell_bounds(points, grid)
        _plot_cell(ax, points, grid)
        ax.set_title(name, fontsize=8)

    for ax in axes[len(cells):]:
        ax.axis("off")

    out_dir = Path(__file__).resolve().parent / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cell_struts_2d.png"
    fig.savefig(out_path)
    plt.close(fig)

    assert out_path.exists(), "Expected plot file was not created."


def test_2d_cell_parameter_ranges():
    parameter_ranges = {
        strut_data_2d.get_cell_strut_data_2d: (0.0, 0.5),
        strut_data_2d.get_diamond_data_2d: (0.0, 1.0),
        strut_data_2d.get_rect_pivot_data_2d: (0.0, 0.5),
        strut_data_2d.get_inner_square_data_2d: (0.0, 0.5),
        strut_data_2d.get_hexagon_star_data_2d: (0.0, 0.5),
        strut_data_2d.get_triangle_lattice_data_2d: (0.0, 1.0),
        strut_data_2d.get_octagon_spoke_data_2d: (0.0, 0.5),
        strut_data_2d.get_center_diamond_data_2d: (0.0, 0.5),
        strut_data_2d.get_triple_contact_web_data_2d: (0.0, 0.5),
        strut_data_2d.get_quad_contact_ladder_data_2d: (0.0, 0.25),
    }

    for func, (t_min, t_max) in parameter_ranges.items():
        span = t_max - t_min
        t_low = t_min + 0.2 * span
        t_high = t_min + 0.8 * span

        points_low, grid_low = func(t=t_low)
        points_high, grid_high = func(t=t_high)
        _assert_cell_bounds(points_low, grid_low)
        _assert_cell_bounds(points_high, grid_high)
        assert not np.allclose(points_low, points_high), "Parameter changes should update points."

        with pytest.raises(AssertionError):
            func(t=t_min - 0.1 * span - 1e-6)
        with pytest.raises(AssertionError):
            func(t=t_max + 0.1 * span + 1e-6)
