import numpy as np
from dolfinx import mesh, fem
from mpi4py import MPI
import ufl
import basix.ufl

from cellgen import normalize_levelset
from cellgen.materials import StructuralSteel
from cellgen.utils import element_centroids, min_mesh_size


def initialize_L_bracket(return_velocity_bcs=False):
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        n = [100, 100],
        cell_type=mesh.CellType.quadrilateral,
    )
    mat = StructuralSteel
    elem_rect = basix.ufl.element(
        family="P", cell=msh.topology.cell_name(), degree=1
    )
    V1 = fem.functionspace(msh, elem_rect)
    V2 = fem.functionspace(msh, ("CG", 1, (msh.topology.dim,)))

    phi0 = fem.Function(V1)
    phi0.x.array[:] = 1
    coords = V1.tabulate_dof_coordinates()
    for i in range(5):
        for j in range(5):
            cx = 0.1 + i * 0.2
            cy = 0.1 + j * 0.2
            radius = 0.05

            dist = np.sqrt((coords[:, 0] - cx) ** 2 + (coords[:, 1] - cy) ** 2)
            phi0.x.array[dist < radius] = -1
    
    # also remove the upper right corner
    dist_upper_right = np.logical_and(coords[:, 0] > 0.4, coords[:, 1] > 0.4)
    phi0.x.array[dist_upper_right] = -1   # set the upper right corner to be void  
    phi0 = normalize_levelset(phi0, h_min=min_mesh_size(msh))

    def fixed_end(xx):
        return np.logical_and(np.logical_and(xx[0] >= 0, xx[0] <= 0.4), np.isclose(xx[1], 1.0, atol=1e-3))

    def load_bnd(xx):
        return np.logical_and(np.isclose(xx[0], 1.0, atol=1e-5), np.isclose(xx[1], 0.38, atol=0.02))
    
    fixed_facets = mesh.locate_entities_boundary(msh, 1, fixed_end)
    fixed_dofs = fem.locate_dofs_topological(V2, 1, fixed_facets)
    bc = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_dofs, V2)
    bcs = [bc]

    load_boundary = mesh.locate_entities_boundary(msh, 1, load_bnd)
    ds_load = ufl.Measure(
        "ds", domain=msh, subdomain_data=mesh.meshtags(
            msh, 1, load_boundary,
        np.full(len(load_boundary), 1, dtype=np.int32)), subdomain_id=1
    )
    elem_center =element_centroids(msh)
    design_mask = np.logical_or(elem_center[:, 0] < 0.4, elem_center[:, 1] < 0.4).astype(bool)  # exclude the upper right part
    
    if return_velocity_bcs:
        # add the fixed dofs into the V1 space to ensure the level set function is also fixed at the boundary
        fixed_dofs_V1 = fem.locate_dofs_topological(V1, 1, fixed_facets)
        velocity_bc = fem.dirichletbc(fem.Constant(msh,  0.0), fixed_dofs_V1, V1)  
        velocity_bcs = [velocity_bc]
        return mat, msh, V1, V2, phi0, bcs, ds_load, design_mask, velocity_bcs 
    else:
        return mat, msh, V1, V2, phi0, bcs, ds_load, design_mask 