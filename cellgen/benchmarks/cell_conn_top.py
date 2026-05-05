import numpy as np
from dolfinx import fem, mesh
from mpi4py import MPI
from dolfinx_mpc import MultiPointConstraint

from cellgen.materials import StructuralSteel
from cellgen.cells import StrutCell, build_cell_levelset
from cellgen.cells.data import get_diamond_data_2d, get_rect_pivot_data_2d
from cellgen.sdf import normalize_levelset
from cellgen.utils import Region, min_mesh_size


def build_geometry():
    target_region = Region([-1.55, 0.0], [1.55, 1.0], dim=2)
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [[target_region.xmin, target_region.ymin], [target_region.xmax, target_region.ymax]],
        [120, 32],
        cell_type=mesh.CellType.quadrilateral,
    )
    V1 = fem.functionspace(msh, ("CG", 1))
    V0 = fem.functionspace(msh, ("DG", 0))

    # Cell is defined in canonical local coordinates.
    cell_region = Region([0.0, 0.0], [1.0, 1.0], dim=2)
    points_left, grid_left = get_diamond_data_2d(t=0.1)
    points_right, grid_right = get_rect_pivot_data_2d(t=0.25)
    cell_left = StrutCell(region=cell_region, points=points_left, grid=grid_left)
    cell_right = StrutCell(region=cell_region, points=points_right, grid=grid_right)

    # Two placed cells on left and right regions.
    left_region = Region([-1.5, 0.0], [-0.5, 1.0], dim=2)
    right_region = Region([0.5, 0.0], [1.5, 1.0], dim=2)

    phi_left = build_cell_levelset(cell=cell_left, V1=V1, region=left_region, resolution=(32, 32), diameter=0.1)
    phi_right = build_cell_levelset(cell=cell_right, V1=V1, region=right_region, resolution=(32, 32), diameter=0.1)

    # Union of solids in level-set form (phi > 0 is solid) via pointwise min.
    phi = fem.Function(V1, name="phi_composed")
    phi.x.array[:] = np.maximum(phi_left.x.array, phi_right.x.array)  # add : using maximum (since lsf)

    # Force filled parts: center strip and boundary strips.
    dof_coords = V1.tabulate_dof_coordinates()[:, :2]
    x = dof_coords[:, 0]
    fill_center = (x >= -0.5) & (x <= 0.5)
    fill_left_boundary = (x >= -1.55) & (x <= -1.5)
    fill_right_boundary = (x >= 1.5) & (x <= 1.55)
    fill_mask = fill_center | fill_left_boundary | fill_right_boundary
    phi.x.array[fill_mask] = 1.0
    phi = normalize_levelset(phi, h_min=min_mesh_size(msh))
    # dig holes at the center position

    # =============== build density field using interpolate ========================
    phi_dg0 = fem.Function(V0, name="phi_dg0")
    phi_dg0.interpolate(phi)
    rho = fem.Function(V0, name="rho_composed")
    rho.x.array[:] = (phi_dg0.x.array >= 0).astype(np.float32)
    return msh, phi, rho


def initialize_cell_dataset_generation():
    msh, phi, rho = build_geometry()
    V0 = fem.functionspace(msh, ("DG", 0))
    V1 = fem.functionspace(msh, ("Lagrange", 1))
    V2 = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim,)))

    def fixed_bnd(xx):
        return np.logical_and(np.isclose(xx[0], 1.55,  atol=1e-5))

    def periodic_master(xx):
        return np.isclose(xx[1], 0, atol=1e-5)

    def periodic_relation(xx):
        """
        Cast slave boundary to the master boundary
        :param xx:
        :return:
        """
        out_x = np.zeros_like(xx)
        out_x[0] = xx[0]
        out_x[1] = xx[1] - 1
        out_x[2] = xx[2]
        return out_x

    def load_bnd(xx):
        return np.logical_and(np.isclose(xx[0], -1.55, atol=1e-5))

    mat = StructuralSteel
    mpc = MultiPointConstraint()
    mpc.add_constraint(,)

    return mat, msh, V0, V1, V2