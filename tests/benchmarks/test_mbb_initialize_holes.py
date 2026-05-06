import numpy as np
import matplotlib.pyplot as plt
from dolfinx import fem, mesh
from mpi4py import MPI

from cellgen.benchmarks.init_holes import initialize_holes
from cellgen.utils import Region


def _plot_holes_2d(phi: fem.Function, title: str) -> None:
    r"""Plot the 2D level-set field as a colored point cloud."""
    coords = phi.function_space.mesh.geometry.x
    x = coords[:, 0]
    y = coords[:, 1]

    fig, ax = plt.subplots(figsize=(10, 4), dpi=120, constrained_layout=True)
    c = ax.scatter(x, y, c=phi.x.array, cmap="coolwarm", s=8)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    fig.colorbar(c, ax=ax, label="phi")
    plt.show()


def _plot_holes_3d(phi: fem.Function, title: str, max_points: int = 12000) -> None:
    r"""Plot the 3D level-set field as a colored point cloud."""
    coords = phi.function_space.mesh.geometry.x
    values = phi.x.array

    if coords.shape[0] > max_points:
        idx = np.linspace(0, coords.shape[0] - 1, max_points, dtype=int)
        coords = coords[idx]
        values = values[idx]

    fig = plt.figure(figsize=(9, 6), dpi=120, constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    p = ax.scatter(
        coords[:, 0], coords[:, 1], coords[:, 2],
        c=values,
        cmap="coolwarm",
        s=5,
        alpha=0.75,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(title)
    fig.colorbar(p, ax=ax, pad=0.1, label="phi")
    plt.show()


def test_initialize_holes_2d_6x3_visual() -> None:
    r"""Show a :math:`2\times1` 2D structure with :math:`6\times3` holes."""
    L = 2.0
    W = 1.0
    hole_x = 6
    hole_y = 3

    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [L, W]], dtype=float),
        [120, 60],
        cell_type=mesh.CellType.quadrilateral,
    )
    V = fem.functionspace(msh, ("P", 1))

    phi = fem.Function(V)
    phi.x.array[:] = 1.0
    phi.x.scatter_forward()

    phi = initialize_holes(
        phi0=phi,
        region=Region([0.0, 0.0], [L, W], dim=2),
        holes=(hole_x, hole_y),
        radius=0.1,
        void_factors=1.0,
    )
    phi.x.scatter_forward()

    print(f"2D 6x3 holes: min(phi)={phi.x.array.min():.6f}, max(phi)={phi.x.array.max():.6f}")
    assert np.min(phi.x.array) < 0.0, "Expected negative values inside 2D holes."

    _plot_holes_2d(phi, "initialize_holes: 2D domain (2 x 1), holes = 6 x 3")


def test_initialize_holes_3d_4x2x2_visual() -> None:
    r"""Show a 3D structure with :math:`4\times2\times2` holes."""
    L = 2.0
    W = 1.0
    H = 1.0
    hole_x = 4
    hole_y = 2
    hole_z = 2

    msh = mesh.create_box(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0, 0.0], [L, W, H]], dtype=float),
        [36, 18, 18],
    )
    V = fem.functionspace(msh, ("P", 1))

    phi = fem.Function(V)
    phi.x.array[:] = 1.0
    phi.x.scatter_forward()

    phi = initialize_holes(
        phi0=phi,
        region=Region([0.0, 0.0, 0.0], [L, W, H], dim=3),
        holes=(hole_x, hole_y, hole_z),
        radius=0.08,
        void_factors=1.0,
    )
    phi.x.scatter_forward()

    print(f"3D 4x2x2 holes: min(phi)={phi.x.array.min():.6f}, max(phi)={phi.x.array.max():.6f}")
    assert np.min(phi.x.array) < 0.0, "Expected negative values inside 3D holes."

    _plot_holes_3d(phi, "initialize_holes: 3D domain, holes = 4 x 2 x 2")


if __name__ == "__main__":
    test_initialize_holes_2d_6x3_visual()
    test_initialize_holes_3d_4x2x2_visual()

