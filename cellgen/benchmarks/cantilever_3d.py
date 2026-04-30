import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh
import ufl

from cellgen.materials import StructuralSteel
from cellgen.benchmarks.init_holes import initialize_holes
from cellgen.sdf import normalize_levelset
from cellgen.utils import element_centroids, min_mesh_size

from dolfinx.io import XDMFFile



"""
3d cantilever problem, used for the simplest 3d case test

"""

def initialize_cantilever_3d():
    msh = mesh.create_box(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.25]]),
        n = [100, 50, 25],
        cell_type=mesh.CellType.hexahedron,
    )
    mat = StructuralSteel
    V1 = fem.functionspace(msh, ("P", 1))
    V2 = fem.functionspace(msh, ("P", 1, (msh.geometry.dim,)))

    phi0 = fem.Function(V1)
    phi0.x.array[:] = 1

    # initialize 6x 3 x2 holes
    phi0 = initialize_holes(
        phi0, L=1.0, W=0.5, H=0.25, hole_x=6, hole_y=3, hole_z=2, radius=0.02, void_factors=(6.0, 3.0, 3.0), dim=3
    )
    h_min = min_mesh_size(msh)
    phi0 = normalize_levelset(phi0, h_min=h_min)

    def fixed_end(xx):
        return np.isclose(xx[0], 0.0, atol=1e-5)   # fix all the left end

    def load_bnd(xx):
        """
        End bottom
        :param xx:
        :return:
        """
        return np.isclose(xx[0], 1.0, atol=0.05) & np.isclose(xx[1], 0.0, atol=1e-5) &\
            np.isclose(xx [2], 0.125, atol=0.025)  # apply load on the right end middle part

    fixed_facets = mesh.locate_entities_boundary(msh, 2, fixed_end)
    load_boundary = mesh.locate_entities_boundary(msh, 2, load_bnd)
    ds_load = ufl.Measure(
        "ds", domain=msh, subdomain_data=mesh.meshtags(
            msh, 2, load_boundary,
        np.full(len(load_boundary), 1, dtype=np.int32)), subdomain_id=1
    )
    bc = fem.DirichletBC(
        fem.Constant((0., 0., 0.)),
        fem.locate_dofs_topological(V2, 2, fixed_facets),
        V2,
    )
    bcs = [bc]
    return mat, msh, V1, V2, phi0, bcs, ds_load
