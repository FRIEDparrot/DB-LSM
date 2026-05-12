import numpy as np
from dolfinx import mesh, fem
from mpi4py import MPI
import ufl

from cellgen.sdf import reinitialize_level_set
from cellgen.materials import StructuralSteel
from cellgen.benchmarks import initialize_holes
from cellgen.utils import Region

"""
Cantilever beam with loads applied at the bottom face
"""


def initialize_cantilever_example_bottom(
    L = 1.0,
    H = 0.5,
    elx = 100,
    ely = 70,
    hole_x = 5,
    hole_y = 3,
):
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [L, H]]),
        [elx, ely],
        cell_type=mesh.CellType.quadrilateral
    )
    # Define material properties (dummy for now)
    mat = StructuralSteel
    # initialize the level-set function, set it as cos functions
    V1 = fem.functionspace(msh,("P", 1))

    phi0 = fem.Function(V1)
    region = Region([0.0, 0.0], [L, H], dim=2)
    phi0 = initialize_holes(phi0=phi0, region=region, holes=np.array([hole_x, hole_y]), void_factors=(4.0, 2.0), radius=0.025)
    phi0 = reinitialize_level_set(phi0)

    V2 = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))
    fixed_facets = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[0], 0.0)) # left boundary is fixed
    fixed_dofs = fem.locate_dofs_topological(V2, 1, fixed_facets)
    fixed_bc = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_dofs, V2)
    bcs = [fixed_bc]
    load_boundary = mesh.locate_entities_boundary(
        msh, 1,
        lambda x:np.logical_and(np.isclose(x[0], L, atol=0.05), np.isclose(x[1], 0, atol=1e-3))
    )
    ds_load = ufl.Measure(
        "ds", domain=msh, subdomain_data=mesh.meshtags(
        msh, 1, load_boundary,
        np.full(len(load_boundary), 1, dtype=np.int32)),
    subdomain_id=1)

    return mat, msh, V1, V2, phi0, bcs, ds_load
