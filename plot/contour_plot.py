from __future__ import annotations

from pathlib import Path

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
