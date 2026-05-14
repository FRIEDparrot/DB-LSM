import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh, io
import ufl

from cellgen import normalize_levelset
from cellgen.benchmarks.init_holes import initialize_holes
from cellgen.materials import StructuralSteel
from cellgen.utils import Region, min_mesh_size, element_centroids


def initialize_gripper_2d(
        L=2.0, W=1.0, elx=100, ely=50, hole_x=5, hole_y=3
):
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [L, W]]),
        n=[elx, ely],  # [80, 60] for real case
        cell_type=mesh.CellType.quadrilateral,
    )
    V1 = fem.functionspace(msh, ("P", 1))
    V2 = fem.functionspace(msh, ("P", 1, (msh.topology.dim,)))

    phi0 = fem.Function(V1)
    phi0.x.array[:] = 1

    # initialize 6x 3 holes
    phi0 = initialize_holes(
        phi0,
        region=Region([0.0, 0.0], [L, W], dim=2),
        holes=(hole_x, hole_y),
        radius=0.05,
        void_factors=(4.0, 2.0),
    )
    h_min = min_mesh_size(msh)
    phi0 = normalize_levelset(phi0, h_min=h_min)
    coords = V1.tabulate_dof_coordinates()

    def clamp_location(xx):
        return (xx[:, 0] > 1.5) & (xx[:, 0] <= 2.0) & (xx[:, 1] > 0.75)

    def gripper_contact(xx):
        return (xx[:, 0] > 1.5) & (xx[:, 0] <= 2.0) & (xx[:, 1] > 0.75) & (xx[:, 1] < 0.8)

    def corner_support(xx):
        return (xx[:, 0] < 0.04) & (xx[:, 1] < 0.04)

    def input_load_position(xx):
        return (xx[:, 0] < 0.04) & (xx[:, 1] > 0.96)  # small segment for Fin, avoid the roller region

    # add 0.05 offset to inner for clamp
    phi0.x.array[:] = np.where(clamp_location(coords), -1.0, phi0.x.array[:])
    phi0.x.array[:] = np.where(gripper_contact(coords), 1.0, phi0.x.array[:])   # set the contact region
    phi0.x.array[:] = np.where(corner_support(coords), 1.0, phi0.x.array[:])   # set the corner support region
    phi0.x.array[:] = np.where(input_load_position(coords), 1.0, phi0.x.array[:])   # set the input load region

    # give a small fixed corner to
    def fixed_corner(xx):
        return np.isclose(xx[0], 0.0, atol=0.02) & np.isclose(xx[1], 0.0, atol=0.02)

    def roller_point(xx):
        return (xx[0] >= 0) & (xx[0] < 1.5) & np.isclose(xx[1], W, atol=1e-5)

    bc_support = fem.dirichletbc(
        fem.Constant(msh, (0., 0.)), fem.locate_dofs_geometrical(V2, fixed_corner), V2
    )
    # roller condition
    roller_bnd = mesh.locate_entities_boundary(msh, 1, roller_point)
    roller_dofs = fem.locate_dofs_topological(V2.sub(1), 1, roller_bnd)
    bc_roller = fem.dirichletbc(fem.Constant(msh, 0.0), roller_dofs, V2.sub(1))
    # Prescribe a displacement at Fout
    bcs = [bc_support, bc_roller]

    def F1_location(xx):
        return np.isclose(xx[0], 0.0, atol=1e-5) & np.isclose(xx[1], W, atol=0.05)

    def F2_location(xx):
        return (
                (xx[0] > 1.5) & (xx[0] <= 2)  # exterior right boundary segment (Fout location)
            & np.isclose(xx[1], 0.8, atol=1e-5) # small segment for Fout, avoid the clamp region
        )

    ds_Fin_idx = mesh.locate_entities_boundary(msh, 1, F1_location)
    ds_Fout_idx = mesh.locate_entities(msh, 1, F2_location)  # interior faces
    fin_tag = np.full(ds_Fin_idx.shape, 1, dtype=np.int32)
    fout_tag = np.full(ds_Fout_idx.shape, 2, dtype=np.int32)
    # --- build ONE meshtags object ---
    facet_tags_input = mesh.meshtags(msh, 1, ds_Fin_idx, fin_tag)
    facet_tags_output = mesh.meshtags(msh, 1, ds_Fout_idx, fout_tag)   # create tags

    # --- define measure ---
    ds_Fin = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags_input)(1)  # restrict to tag 1
    dS_Fout = ufl.Measure("dS", domain=msh, subdomain_data=facet_tags_output)(2)  # restrict to tag 1

    elem_center = element_centroids(msh)
    design_mask = np.where(
        clamp_location(elem_center) | corner_support(elem_center) | input_load_position(elem_center),
    0, 1).astype(bool) # exclude the clamp region
    return StructuralSteel, msh, V1, V2, phi0, bcs, ds_Fin, dS_Fout, design_mask


def main():
    import os
    os.chdir(os.path.dirname(__file__))
    mat, msh, V1, V2, phi0, bcs, ds_Fin, ds_Fout, design_mask = initialize_gripper_2d()
    with io.XDMFFile(msh.comm, "gripper_2d.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        phi0.name="phi0"
        xdmf.write_function(phi0)


if __name__ == "__main__":
    main()
