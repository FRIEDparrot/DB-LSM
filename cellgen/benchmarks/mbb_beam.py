import numpy as np
from dolfinx import mesh, fem
from mpi4py import MPI
import ufl

from cellgen.sdf import reinitialize_level_set
from cellgen.materials import StructuralSteel



def initialize_mbb_beam_example(
    L = 1.5,
    H = 0.5,
    elx = 100,
    ely = 35,
    hole_x = 4,
    hole_y = 2,
):
    def symmetric_facet(xx):
        return np.isclose(xx[0], 0.0, atol=1e-5)

    def roller_point(xx):
        return np.logical_and(np.isclose(xx[0], L, atol= 2*L/ elx), np.isclose(xx[1], 0.0, atol=2*H/ely))  # Bottom-right corner

    def load_band(xx):
        return np.logical_and(np.isclose(xx[0], 0.0, atol=2*L /elx), np.isclose(xx[1], H, atol=2*H/ely))  # Top-left corner band load

    # Create mesh
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [L, H]]),
        [elx, ely],
        cell_type=mesh.CellType.quadrilateral
    )

    mat = StructuralSteel
    V1 = fem.functionspace(msh, ("P", 1))
    V2 = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim,)))

    # MBB boundary conditions:
    # 1. Left side: x-roller — fix only the x-displacement (symmetry condition)
    left_facets = mesh.locate_entities_boundary(msh, 1, symmetric_facet)
    left_dofs_x = fem.locate_dofs_topological(V2.sub(0), 1, left_facets)
    bc_left = fem.dirichletbc(fem.Constant(msh, 0.0), left_dofs_x, V2.sub(0))

    # 2. Right bottom corner: pin — fix both x and y displacements
    right_bottom_facets = mesh.locate_entities_boundary(msh, 1,roller_point)
    right_bottom_dofs_y = fem.locate_dofs_topological(V2.sub(1), 1, right_bottom_facets)
    bc_right_bottom = fem.dirichletbc(fem.Constant(msh, 0.0), right_bottom_dofs_y, V2.sub(1))

    bcs = [bc_left, bc_right_bottom]

    # Initialize level-set with cosine holes pattern
    phi0 = fem.Function(V1)
    coords = msh.geometry.x
    x = coords[:, 0]
    y = coords[:, 1]
    phi0.x.array[:] = np.ones_like(x)

    # compute the hole placement
    r = 0.02
    hole_centers_x = np.linspace(0.1 * L, 0.9 * L, hole_x)
    hole_centers_y = np.linspace(H/2 - 2 * r * hole_y, H/2 + 2 * r * hole_y, hole_y)
    for cx in hole_centers_x:
        for cy in hole_centers_y:
            phi0.x.array[:] = np.minimum(phi0.x.array, np.sqrt((x - cx)**2 + (y - cy)**2) - r)

    phi0.x.scatter_forward()
    phi0 = reinitialize_level_set(phi0)

    # Load: downward line load over a small segment at the top-left corner
    load_boundary = mesh.locate_entities_boundary(msh, 1, load_band)
    ds_load = ufl.Measure(
        "ds", domain=msh, subdomain_data=mesh.meshtags(
            msh, 1, load_boundary,
            np.full(len(load_boundary), 1, dtype=np.int32)), subdomain_id=1
    )

    return mat, msh, V1, V2, phi0, bcs, ds_load
