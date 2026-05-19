import numpy as np
from dolfinx import mesh, fem
from mpi4py import MPI
import ufl

from cellgen.sdf import reinitialize_level_set
from cellgen.materials import StructuralSteel


def initialize_cantilever_example_mid(
    L = 1.0,
    H = 0.5,
    elx = 100,
    ely = 50,
    hole_x = 6,
    hole_y = 4,
    cond="holes",
    return_velocity_bcs=False,
):
    # Create mesh
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [L, H]]),
        [elx, ely],
        cell_type=mesh.CellType.quadrilateral
    )
    # Define material properties (dummy for now)
    mat = StructuralSteel
    V1 = fem.functionspace(msh,("P", 1))
    V2 = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))

    # initialize the level-set function, set it as cos functions
    phi0 = fem.Function(V1)
    coords = V1.tabulate_dof_coordinates()   # get the coordinates of the mesh points
    x = coords[:, 0]
    y = coords[:, 1]
    if cond == "holes":
        phi0.x.array[:] = np.cos(hole_x * np.pi * x/L) * np.cos(hole_y * np.pi * y/H) + 0.15
    elif cond == "single hole":
        cx, cy = L/2, H/2
        r = 0.1
        phi0.x.array[:] = np.sqrt((x - cx)**2 + (y - cy)**2) - r
    else:
        raise ValueError(f"Unknown condition: {cond}")
    phi0.x.scatter_forward()
    phi0 = reinitialize_level_set(phi0)
    
    fixed_facets = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[0], 0.0)) # left boundary is fixed
    fixed_dofs = fem.locate_dofs_topological(V2, 1, fixed_facets)
    fixed_bc = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_dofs, V2)
    bcs = [fixed_bc]

    

    load_boundary = mesh.locate_entities_boundary(
        msh, 1,
        lambda x:np.logical_and(np.isclose(x[0], L), np.isclose(x[1], H/2, atol=0.02))
    )
    ds_load = ufl.Measure(
        "ds", domain=msh, subdomain_data=mesh.meshtags(
        msh, 1, load_boundary,
        np.full(len(load_boundary), 1, dtype=np.int32)), subdomain_id=1)

    if not return_velocity_bcs:
        return mat, msh, V1, V2, phi0, bcs, ds_load
    else:
        fixed_dofs_v = fem.locate_dofs_topological(V1, 1, fixed_facets)
        veloctiy_bc = fem.dirichletbc(fem.Constant(msh, 0.0), fixed_dofs_v, V1)
        veloctiy_bcs = [veloctiy_bc]
        return mat, msh, V1, V2, phi0, bcs, ds_load, veloctiy_bcs