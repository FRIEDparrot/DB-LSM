from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from dolfinx import plot
from dolfinx import mesh

matplotlib.use("Agg")


def _triangulate_vtk_topology(topology: np.ndarray) -> np.ndarray:
    r"""Build triangle connectivity from a VTK-style topology array.

    Parameters
    ----------
    topology:
        VTK topology array with cell sizes interleaved.
    """
    triangles: list[list[int]] = []
    idx = 0
    total = len(topology)
    while idx < total:
        nverts = int(topology[idx])
        idx += 1
        if nverts <= 0:
            continue
        nodes = topology[idx:idx + nverts]
        idx += nverts
        if nverts == 3:
            triangles.append([int(nodes[0]), int(nodes[1]), int(nodes[2])])
        elif nverts > 3:
            for j in range(1, nverts - 1):
                triangles.append([int(nodes[0]), int(nodes[j]), int(nodes[j + 1])])
    return np.asarray(triangles, dtype=np.int32)


def _triangulate_vtk_topology_with_cell_values(
    topology: np.ndarray,
    cell_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Build triangle connectivity together with piecewise-constant triangle values."""
    triangles: list[list[int]] = []
    triangle_values: list[float] = []
    idx = 0
    cell_idx = 0
    total = len(topology)
    while idx < total:
        nverts = int(topology[idx])
        idx += 1
        if nverts <= 0:
            continue
        nodes = topology[idx:idx + nverts]
        idx += nverts
        cell_val = float(cell_values[cell_idx])
        if nverts == 3:
            triangles.append([int(nodes[0]), int(nodes[1]), int(nodes[2])])
            triangle_values.append(cell_val)
        elif nverts > 3:
            for j in range(1, nverts - 1):
                triangles.append([int(nodes[0]), int(nodes[j]), int(nodes[j + 1])])
                triangle_values.append(cell_val)
        cell_idx += 1
    return np.asarray(triangles, dtype=np.int32), np.asarray(triangle_values, dtype=float)


def _cell_to_point_values(
    topology: np.ndarray,
    cell_values: np.ndarray,
    npoints: int,
) -> np.ndarray:
    r"""Approximate point values by averaging surrounding cell data."""
    sums = np.zeros(npoints, dtype=float)
    counts = np.zeros(npoints, dtype=float)
    idx = 0
    cell_idx = 0
    total = len(topology)
    while idx < total:
        nverts = int(topology[idx])
        idx += 1
        if nverts <= 0:
            continue
        nodes = topology[idx:idx + nverts]
        idx += nverts
        val = float(cell_values[cell_idx])
        for node in nodes:
            node_idx = int(node)
            sums[node_idx] += val
            counts[node_idx] += 1.0
        cell_idx += 1
    counts = np.maximum(counts, 1.0)
    return sums / counts


def save_levelset_contour_2d(
    *,
    msh: mesh.Mesh,
    phi: np.ndarray,
    title: str,
    output_path: str | Path,
    dpi: int = 300,
) -> None:
    r"""Save a black/white contour plot of a 2D level-set field.

    Parameters
    ----------
    msh:
        Target mesh used to build the triangulation.
    phi:
        Level-set values aligned with the mesh geometry ordering.
    title:
        Title to show above the plot.
    output_path:
        Target image path.
    dpi:
        Output resolution in dots per inch.
    """
    topology, _, geometry = plot.vtk_mesh(msh)
    triangles = _triangulate_vtk_topology(topology)
    triangulation = mtri.Triangulation(geometry[:, 0], geometry[:, 1], triangles)

    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=dpi)
    ax.tricontourf(
        triangulation,
        phi,
        levels=[-1.0e6, 0.0, 1.0e6],
        colors=["white", "black"],
        antialiased=True,
    )
    ax.tricontour(
        triangulation,
        phi,
        levels=[0.0],
        colors=["0.2"],
        linewidths=0.8,
    )

    ax.set_aspect("equal")
    ax.set_xlim(float(np.min(geometry[:, 0])), float(np.max(geometry[:, 0])))
    ax.set_ylim(float(np.min(geometry[:, 1])), float(np.max(geometry[:, 1])))
    ax.axis("off")

    ax.set_title(title, fontsize=11)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def save_threshold_contour_2d(
    *,
    msh: mesh.Mesh,
    values: np.ndarray,
    threshold: float,
    title: str,
    output_path: str | Path,
    data_type: Literal["point", "cell"] = "point",
    dpi: int = 300,
) -> None:
    r"""Save a black/white contour plot clipped by a scalar threshold."""
    if data_type == "cell":
        topology, _, geometry = plot.vtk_mesh(msh)
        triangles, triangle_values = _triangulate_vtk_topology_with_cell_values(topology, values)
        triangulation = mtri.Triangulation(geometry[:, 0], geometry[:, 1], triangles)

        fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=dpi)
        binary_values = (triangle_values > threshold).astype(float)
        ax.tripcolor(
            triangulation,
            facecolors=binary_values,
            cmap=matplotlib.colors.ListedColormap(["white", "black"]),
            vmin=0.0,
            vmax=1.0,
            shading="flat",
            edgecolors="none",
        )

        ax.set_aspect("equal")
        ax.set_xlim(float(np.min(geometry[:, 0])), float(np.max(geometry[:, 0])))
        ax.set_ylim(float(np.min(geometry[:, 1])), float(np.max(geometry[:, 1])))
        ax.axis("off")
        ax.set_title(title, fontsize=11)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        return
    elif data_type != "point":
        raise ValueError(f"Unsupported data_type: {data_type}")
    phi = values - threshold
    save_levelset_contour_2d(
        msh=msh,
        phi=phi,
        title=title,
        output_path=output_path,
        dpi=dpi,
    )
