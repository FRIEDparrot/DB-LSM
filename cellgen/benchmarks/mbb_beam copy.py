import numpy as np
from dolfinx import mesh, fem
from mpi4py import MPI
import ufl

from cellgen.sdf import reinitialize_level_set
from cellgen.materials import StructuralSteel


def initialize_mbb_beam_example(
    L = 3.0,
    H = 1.0,
    elx = 150,
    ely = 50,
    hole_x = 6,
    hole_y = 4
):
    # Create mesh
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [L, H]]),
        [elx, ely],
        cell_type=mesh.CellType.quadrilateral
    )

    mat = StructuralSteel
    V1 = fem.functionspace(msh, ("P", 1))

    # Initialize level-set with cosine holes pattern
    phi0 = fem.Function(V1)
    coords = msh.geometry.x
    x = coords[:, 0]
    y = coords[:, 1]
    phi0.x.array[:] = np.cos(hole_x * np.pi * x / L) * np.cos(hole_y * np.pi * y / H) + 0.15
    phi0.x.scatter_forward()
    phi0 = reinitialize_level_set(phi0)

    V2 = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))

    # MBB boundary conditions:
    # 1. Left side: x-roller — fix only the x-displacement (symmetry condition)
    left_facets = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[0], 0.0))
    left_dofs_x = fem.locate_dofs_topological(V2.sub(0), 1, left_facets)
    bc_left = fem.dirichletbc(fem.Constant(msh, 0.0), left_dofs_x, V2.sub(0))

    # 2. Right bottom corner: pin — fix both x and y displacements
    right_bottom_facets = mesh.locate_entities_boundary(
        msh, 1,
        lambda x: np.logical_and(np.isclose(x[0], L,atol=L/ elx), np.isclose(x[1], 0.0, atol=H / ely))
    )
    right_bottom_dofs_y = fem.locate_dofs_topological(V2.sub(1), 1, right_bottom_facets)
    bc_right_bottom = fem.dirichletbc(fem.Constant(msh, 0.0), right_bottom_dofs_y, V2.sub(1))

    bcs = [bc_left, bc_right_bottom]

    # Load: downward line load over a small segment at the top-left corner
    load_boundary = mesh.locate_entities_boundary(
        msh, 1,
        lambda x: np.logical_and(np.isclose(x[1], H), x[0] <= L / elx + 1e-10)
    )
    ds_load = ufl.Measure(
        "ds", domain=msh, subdomain_data=mesh.meshtags(
            msh, 1, load_boundary,
            np.full(len(load_boundary), 1, dtype=np.int32)), subdomain_id=1
    )

    return mat, msh, V1, V2, phi0, bcs, ds_load
