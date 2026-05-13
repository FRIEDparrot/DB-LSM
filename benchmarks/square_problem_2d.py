"""Square quarter-model benchmark under symmetric tensile loading."""

from __future__ import annotations

import numpy as np
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

from cellgen.benchmarks.init_holes import initialize_holes
from cellgen.materials import StructuralSteel
from cellgen.utils import Region


def initialize_square_problem_2d(
        L: float = 0.5,
        H: float = 0.5,
        elx: int = 100,
        ely: int = 100,
        hole_x: int = 4,
        hole_y: int = 4,
        radius: float = 0.03,
        void_factors: tuple[float, float] = (2.0, 2.0),
):
    """
    Build a quarter ``0.5 x 0.5`` square plate model.

    Boundary conditions for quarter symmetry:

    - Right boundary: ``u_x = 0``
    - Bottom boundary: ``u_y = 0``

    Load boundaries for outward traction:

    - Left boundary: traction along ``-x``
    - Top boundary: traction along ``+y``
    """
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [L, H]]),
        [elx, ely],
        cell_type=mesh.CellType.quadrilateral,
    )
    mat = StructuralSteel
    V1 = fem.functionspace(msh, ("P", 1))
    V2 = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))

    phi0 = fem.Function(V1)
    phi0 = initialize_holes(
        phi0=phi0,
        region=Region([0.0, 0.0], [L, H], dim=2),
        holes=(hole_x, hole_y),
        radius=radius,
        void_factors=void_factors,
    )

    # locate the boundaries 
    left = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[0], 0.0, atol=1e-3) & (x[1] >= 1e-3) & (x[1] <= H - 1e-3))
    top = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[1], H, atol=1e-3) & (x[0] >= 1e-3) & (x[0] <= L - 1e-3))
    right = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[0], L, atol=1e-3) & (x[1] >= 1e-3) & (x[1] <= H - 1e-3))
    bottom = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[1], 0.0, atol=1e-3) & (x[0] >= 1e-3) & (x[0] <= L - 1e-3))

    right_dofs_x = fem.locate_dofs_topological(V2.sub(0), 1, right)
    bottom_dofs_y = fem.locate_dofs_topological(V2.sub(1), 1, bottom)
    bc_right = fem.dirichletbc(fem.Constant(msh, 0.0), right_dofs_x, V2.sub(0))
    bc_bottom = fem.dirichletbc(fem.Constant(msh, 0.0), bottom_dofs_y, V2.sub(1))
    bcs = [bc_right, bc_bottom]

    left_tags = np.full(len(left), 1, dtype=np.int32)
    top_tags = np.full(len(top), 2, dtype=np.int32)
    facets = np.hstack((left, top))
    tags = np.hstack((left_tags, top_tags))
    order = np.argsort(facets)
    facet_tags = mesh.meshtags(msh, 1, facets[order], tags[order])
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)

    return mat, msh, V1, V2, phi0, bcs, ds

