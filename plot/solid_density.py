"""Opaque, uncut solid voxel bodies and reusable density picture groups."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyvista as pv


def density_solid_grid(density: np.ndarray, *, threshold=0.5, bounds=(0, 1, 0, 1, 0, 1)):
    """Select whole solid voxel cells, retaining their 3D volumes.

    :param density: Cell-centered density array [Nx, Ny, Nz], ordered x,y,z.
    :param threshold: Keep cells with density >= threshold, including equality.
    :param bounds: (xmin, xmax, ymin, ymax, zmin, zmax).
    :return: PyVista UnstructuredGrid of solid hexahedra. No surface extraction,
        smoothing, cropping, cavity filling or coordinate decimation is used.
    """
    values = np.asarray(density, dtype=float)
    if values.ndim != 3 or min(values.shape) < 1 or not np.all(np.isfinite(values)):
        raise ValueError("density must be a finite nonempty [Nx, Ny, Nz] array.")
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (6,) or not np.all(np.isfinite(bounds)) or np.any(bounds[1::2] <= bounds[::2]):
        raise ValueError("bounds must define a finite box of positive extent.")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite.")
    grid = pv.ImageData(dimensions=np.array(values.shape) + 1,
                        spacing=(bounds[1::2] - bounds[::2]) / values.shape,
                        origin=bounds[::2])
    grid.cell_data["density"] = values.ravel(order="F")
    return grid.threshold(value=float(threshold), scalars="density", preference="cell")


def plot_solid_density_group(
    densities: Sequence[np.ndarray], *, titles: Sequence[str] | None = None,
    thresholds: float | Sequence[float] = 0.5, colors: str | Sequence[str] = "#247EA2",
    columns: int = 2, panel_size: tuple[int, int] = (600, 520),
    output_path: str | Path | None = None,
) -> np.ndarray:
    """Render a reusable group of opaque, complete solid density bodies.

    :param densities: Sequence of cell-centered [Nx, Ny, Nz] arrays.
    :param titles: Optional text for each panel.
    :param thresholds: One threshold or a threshold per body; no implicit cuts.
    :param colors: One color or a color per panel.
    :param columns: Number of picture-group columns.
    :param panel_size: Pixel width and height of each panel.
    :param output_path: Optional PNG output file.
    :return: RGB/RGBA screenshot array [H, W, C]. An enclosed cavity is naturally
        hidden by the opaque exterior; this function never cuts it open.
    """
    count = len(densities)
    if count == 0 or columns < 1:
        raise ValueError("Supply at least one density and a positive column count.")
    titles = list(titles) if titles is not None else [""] * count
    levels = [float(thresholds)] * count if np.isscalar(thresholds) else list(thresholds)
    palette = [colors] * count if isinstance(colors, str) else list(colors)
    if any(len(items) != count for items in (titles, levels, palette)):
        raise ValueError("titles, thresholds and colors must match the density count.")
    rows = (count + columns - 1) // columns
    plotter = pv.Plotter(shape=(rows, columns), off_screen=True,
                         window_size=(panel_size[0] * columns, panel_size[1] * rows), border=False)
    try:
        for i, (density, title, level, color) in enumerate(zip(densities, titles, levels, palette)):
            plotter.subplot(i // columns, i % columns)
            plotter.set_background("white")
            solid = density_solid_grid(density, threshold=level)
            if solid.n_cells:
                plotter.add_mesh(solid, color=color, opacity=1.0, show_edges=False)
            else:
                plotter.add_text("No solid voxels at this threshold", position="lower_left", font_size=10)
            if title:
                plotter.add_text(title, position="upper_left", font_size=12, color="#222222")
            # Fixed framing preserves unit-cell scale even for a small body.
            plotter.camera_position = [(2.0, -2.0, 1.8), (0.5, 0.5, 0.5), (0, 0, 1)]
            plotter.camera.parallel_projection = True
            plotter.camera.parallel_scale = 0.93
        image = plotter.screenshot(return_img=True)
        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            plotter.screenshot(str(path))
        return image
    finally:
        plotter.close()
