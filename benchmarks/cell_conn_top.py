import dolfinx.io
import numpy as np
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from dolfinx_mpc import MultiPointConstraint

from cellgen.materials import StructuralSteel
from cellgen.benchmarks.init_holes import initialize_holes
from cellgen.cells import StrutCell, build_cell_levelset, build_cell_density, CellSectionType
from cellgen.cells.data import get_diamond_data_2d, get_rect_pivot_data_2d
from cellgen.sdf import normalize_levelset
from cellgen.utils import Region, min_mesh_size, element_centroids


def build_geometry(
        nx: int = 120,
        ny: int = 32,
        resolution=(32, 32),
        diameter: float = 0.1,
):
    target_region = Region([-1.55, 0.0], [1.55, 1.0], dim=2)
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [[target_region.xmin, target_region.ymin], [target_region.xmax, target_region.ymax]],
        [nx, ny],
        cell_type=mesh.CellType.quadrilateral,
    )
    V1 = fem.functionspace(msh, ("CG", 1))
    V0 = fem.functionspace(msh, ("DG", 0))

    # Cell definition remains canonical; placement is through target regions.
    cell_region = Region([0.0, 0.0], [1.0, 1.0], dim=2)
    points_left, grid_left = get_rect_pivot_data_2d(t=0.25)
    points_right, grid_right = get_diamond_data_2d(t=0.1)
    cell_left = StrutCell(region=cell_region, points=points_left, grid=grid_left)
    cell_right = StrutCell(region=cell_region, points=points_right, grid=grid_right)

    left_region = Region([-1.5, 0.0], [-0.5, 1.0], dim=2)
    right_region = Region([0.5, 0.0], [1.5, 1.0], dim=2)

    phi_left = build_cell_levelset(
        cell=cell_left, V1=V1, region=left_region, resolution=resolution, diameter=diameter
    )
    phi_right = build_cell_levelset(
        cell=cell_right, V1=V1, region=right_region, resolution=resolution, diameter=diameter
    )

    # Union in level-set convention (phi > 0 is solid).
    phi0 = fem.Function(V1, name="phi0")
    phi0.x.array[:] = np.maximum(phi_left.x.array, phi_right.x.array)

    # Force solid in center and boundary strips.
    dof_coords = V1.tabulate_dof_coordinates()[:, :2]
    x = dof_coords[:, 0]
    fill_center = (x >= -0.5) & (x <= 0.5)
    fill_left_boundary = (x >= -1.55) & (x <= -1.5)
    fill_right_boundary = (x >= 1.5) & (x <= 1.55)
    fill_mask = fill_center | fill_left_boundary | fill_right_boundary
    phi0.x.array[fill_mask] = 1.0
    initialize_holes(phi0,)
    phi0 = normalize_levelset(phi0, h_min=min_mesh_size(msh))

    phi_dg0 = fem.Function(V0, name="phi0_dg0")
    phi_dg0.interpolate(phi0)
    rho0 = fem.Function(V0, name="rho0")
    rho0.x.array[:] = (phi_dg0.x.array >= 0.0).astype(np.float64)

    rho_arr_left, cord_l = cell_left.to_binary(diameter=diameter, resolution=resolution, section=CellSectionType.CIRCLE)
    rho_arr_right, cord_r = cell_right.to_binary(diameter=diameter, resolution=resolution, section=CellSectionType.CIRCLE)
    vf_left = np.mean(rho_arr_left)
    vf_right =np.mean(rho_arr_right)
    return msh, V0, V1, phi0, rho0, vf_left, vf_right


def initialize_cell_conn_top(
        nx: int = 120,
        ny: int = 32,
        resolution=(32, 32),
        diameter: float = 0.1,
):
    msh, V0, V1, phi0, rho0, vf1, vf2 = build_geometry(nx=nx, ny=ny, resolution=resolution, diameter=diameter)
    mat = StructuralSteel
    vf = (vf1 + vf2) / 2
    V2 = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))

    def fixed_bnd(xx):
        return np.isclose(xx[0], 1.55, atol=1e-6)

    def load_bnd(xx):
        return np.isclose(xx[0], -1.55, atol=1e-6)

    fixed_facets = mesh.locate_entities_boundary(msh, 1, fixed_bnd)
    fixed_dofs = fem.locate_dofs_topological(V2, 1, fixed_facets)
    fixed_bc = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_dofs, V2)
    bcs = [fixed_bc]

    load_boundary = mesh.locate_entities_boundary(msh, 1, load_bnd)
    ds_load = ufl.Measure(
        "ds",
        domain=msh,
        subdomain_data=mesh.meshtags(
            msh,
            1,
            load_boundary,
            np.full(len(load_boundary), 1, dtype=np.int32),
        ),
        subdomain_id=1,
    )

    def periodic_master(xx):
        return np.isclose(xx[1], 0.0, atol=1e-6)

    def periodic_slave(xx):
        return np.isclose(xx[1], 1.0, atol=1e-6)

    def periodic_relation(xx):
        out_x = np.copy(xx)
        out_x[1] = xx[1] - 1.0
        return out_x

    mpc = MultiPointConstraint(V2)
    mpc.create_periodic_constraint_geometrical(
        V2,
        periodic_slave,
        periodic_relation,
        bcs,
    )
    mpc.finalize()

    elem_center = element_centroids(msh)
    design_mask = np.logical_and(elem_center[:, 0] >= -0.5, elem_center[:, 0] <= 0.5)

    return (
        mat,
        msh,
        V0,
        V1,
        V2,
        phi0,
        rho0,
        bcs,
        ds_load,
        design_mask,
        mpc,
        periodic_master,
        vf
    )

def main():
    mat, msh, V0, V1, V2, phi0, rho0, bcs, ds_load, design_mask, mpc, periodic_master, vf = initialize_cell_conn_top()
    hmin = min_mesh_size(msh)
    with dolfinx.io.XDMFFile(MPI.COMM_WORLD, "test_nom.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        for t in range(5):
            phi0 = normalize_levelset(phi0, h_min=hmin)
            xdmf.write_function(phi0, t)

if __name__ == "__main__":
    main()
