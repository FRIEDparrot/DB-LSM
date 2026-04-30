import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh, io
import ufl

from cellgen import normalize_levelset
from cellgen.benchmarks.init_holes import initialize_holes
from cellgen.materials import StructuralSteel
from cellgen.utils import min_mesh_size


def initialize_gripper_2d(
        L=2.0, W=1.0, elx=100, ely=50, hole_x=5, hole_y=3, radius=0.02
):
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [L, W]]),
        n=[elx, ely],  # [80, 60] for real case
        cell_type=mesh.CellType.quadrilateral,
    )
    V1 = fem.functionspace(msh, ("P", 1))
    V2 = fem.functionspace(msh, ("P", 1, (msh.geometry.dim,)))

    phi0 = fem.Function(V1)
    phi0.x.array[:] = 1

    # initialize 6x 3 holes
    phi0 = initialize_holes(
        phi0,
        L=L,
        W=W,
        hole_x=hole_x,
        hole_y=hole_y,
        radius=0.05,
        void_factors=(4.0, 2.0),
        dim=2,
    )
    phi0 = normalize_levelset(phi0, h_min=min_mesh_size(msh))
    coords = V1.tabulate_dof_coordinates()

    def clamp_location(xx):
        return (xx[:, 0] > 1.5) & (xx[:, 1] > 0.75)

    def clamp_support(xx):
        return (xx[:, 0] >= 1.5) & (xx[:, 0] <= 2.0) & np.isclose(xx[:, 1], 0.75, atol=0.025)

    # add 0.05 offset to inner for clamp
    phi0.x.array[:] = np.where(clamp_location(coords), -1.0, phi0.x.array[:])
    phi0.x.array[:] = np.where(clamp_support(coords), 1.0, phi0.x.array[:])

    def fixed_column(xx):
        return (xx[0] - 0.25) ** 2 + (xx[1] - 0.3 / 2) ** 2 < 0.075 ** 2

    def roller_point(xx):
        return (xx[0] >= 0) & (xx[0] < 1.5) & np.isclose(xx[1], 1.0, atol=1e-3)

    bc_support = fem.dirichletbc(
        fem.Constant(msh, (0., 0.)), fem.locate_dofs_geometrical(V2, fixed_column), V2
    )
    # roller condition
    roller_bnd = mesh.locate_entities_boundary(msh, 1, roller_point)
    roller_dofs = fem.locate_dofs_topological(V2.sub(1), 1, roller_bnd)
    bc_roller = fem.dirichletbc(fem.Constant(msh, 0.0), roller_dofs, V2.sub(1))

    # create the spring neumann boundary condition
    bcs = [bc_support, bc_roller]

    def F1_location(xx):
        return np.isclose(xx[0], 0.0, atol=1e-5)  & (0.97 < xx[1]) & (xx[1] < 1.0)

    def F2_location(xx):
        return np.isclose(xx[1], 0.75, atol=1e-5) & (1.95 < xx[0]) & (xx[0] < 2.0)

    ds_Fin_bnd = mesh.locate_entities_boundary(msh, 1, F1_location)
    ds_Fout_bnd = mesh.locate_entities_boundary(msh, 1, F2_location)
    fin_tag = 1
    fout_tag = 2
    all_facets = np.hstack([ds_Fin_bnd, ds_Fout_bnd])
    all_tags = np.hstack([
        np.full(len(ds_Fin_bnd), fin_tag, dtype=np.int32),
        np.full(len(ds_Fout_bnd), fout_tag, dtype=np.int32)
    ])

    # --- build ONE meshtags object ---
    facet_tags = mesh.meshtags(msh, 1, all_facets, all_tags)

    # --- define measure ---
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)

    ds_Fin = ds(fin_tag)
    ds_Fout = ds(fout_tag)

    design_mask = np.where(clamp_location(coords), 0.0, 1.0)
    return StructuralSteel, msh, V1, V2, phi0, bcs, ds_Fin, ds_Fout, design_mask


def main():
    import os
    os.chdir(os.path.dirname(__file__))
    msh, V1, V2, phi0, bcs, ds_Fin, ds_Fout, design_mask = initialize_gripper_2d()
    with io.XDMFFile(msh.comm, "gripper_2d.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        phi0.name="phi0"
        xdmf.write_function(phi0)


if __name__ == "__main__":
    main()