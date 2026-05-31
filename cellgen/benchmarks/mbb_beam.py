import numpy as np
from dolfinx import mesh, fem
from mpi4py import MPI
import ufl

from cellgen.materials import StructuralSteel
from cellgen.benchmarks.init_holes import initialize_holes
from cellgen.utils import Region, min_mesh_size
from cellgen.sdf import normalize_levelset

def initialize_mbb_beam_example(
    L = 1.5,
    H = 0.5,
    elx = 120,
    ely = 40,
    hole_x = 4,
    hole_y = 2,
    radius=0.05,
    void_factors=(2.0, 2.0),
    return_velocity_bcs = False
):
    """
    Caution : We must constraint the DOFS in direction Z, or the results will degenerate

    :param L:
    :param H:
    :param elx:
    :param ely:
    :param hole_x:
    :param hole_y:
    :param radius:
    :param void_factors:
    :return:
    """
    def symmetric_facet(xx):
        return np.isclose(xx[0], 0.0, atol=1e-5)

    def roller_point(xx):
        return np.logical_and(np.isclose(xx[0], L, atol= 0.025), np.isclose(xx[1], 0.0, atol=0.025))  # Bottom-right corner

    def load_band(xx):
        return np.logical_and(xx[0] <= 0.025 + 1e-10 , np.isclose(xx[1], H, atol=0.025))  # Top-left corner band load

    # Create mesh
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [L, H]]),
        [elx, ely],
        cell_type=mesh.CellType.quadrilateral
    )
    mat = StructuralSteel
    V1 = fem.functionspace(msh, ("P", 1))
    V2 = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))

    # Initialize level-set with cosine holes pattern
    phi0 = fem.Function(V1)
    phi0.x.array[:] = 1.0  # Start with a solid domain (positive level-set), comment this line to start with full phi = 0
    phi0 = initialize_holes(
        phi0=phi0,
        region=Region([0.0, 0.0], [L, H], dim=2),
        holes=(hole_x, hole_y),
        radius=radius,
        void_factors=void_factors,
    )

    # MBB boundary conditions:
    # 1. Left side: x-roller — fix only the x-displacement (symmetry condition)
    left_facets = mesh.locate_entities_boundary(msh, 1, symmetric_facet)
    left_dofs_x = fem.locate_dofs_topological(V2.sub(0), 1, left_facets)
    bc_left = fem.dirichletbc(fem.Constant(msh, 0.0), left_dofs_x, V2.sub(0))

    # 2. Right bottom corner: pin — fix both x and y displacements
    right_bottom_facets = mesh.locate_entities_boundary(msh, 1, roller_point)
    right_bottom_dofs_y = fem.locate_dofs_topological(V2.sub(1), 1, right_bottom_facets)
    bc_right_bottom = fem.dirichletbc(fem.Constant(msh, 0.0), right_bottom_dofs_y, V2.sub(1))

    bcs = [bc_left, bc_right_bottom]

    # Load: downward line load over a small segment in the top-left corner
    load_boundary = mesh.locate_entities_boundary(msh, 1, load_band)
    ds_load = ufl.Measure(
        "ds", domain=msh, subdomain_data=mesh.meshtags(
            msh, 1, load_boundary,
            np.full(len(load_boundary), 1, dtype=np.int32)), subdomain_id=1
    )
    phi0 = normalize_levelset(phi0, h_min=min_mesh_size(msh))
    if not return_velocity_bcs:
        return mat, msh, V1, V2, phi0, bcs, ds_load
    else:
        # For velocity BCs, we need to return the DOFs for the load boundary as well
        velocity_dofs_left = fem.locate_dofs_topological(V1, 1, left_facets)
        velocity_dofs_right_bottom = fem.locate_dofs_topological(V1, 1, right_bottom_facets)
        velocity_bcs = [fem.dirichletbc(fem.Constant(msh, 0.0), velocity_dofs_left, V1), fem.dirichletbc(fem.Constant(msh, 0.0), velocity_dofs_right_bottom, V1)]
        return mat, msh, V1, V2, phi0, bcs, ds_load, velocity_bcs

if __name__ == "__main__":
    import os 
    os.chdir(os.path.dirname(__file__))
    mat, msh, V1, V2, phi0, bcs, ds_load = initialize_mbb_beam_example(hole_x=0, hole_y=0)  # No holes for visualization  
    from dolfinx.io import XDMFFile
    with XDMFFile(msh.comm, "./exm_init/mbb_beam_mesh.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(phi0)
