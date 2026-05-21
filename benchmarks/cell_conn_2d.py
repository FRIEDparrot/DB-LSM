import dolfinx.io
import numpy as np
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from dolfinx_mpc import MultiPointConstraint

from cellgen.cells.build_strut import build_strut_density
from cellgen.materials import StructuralSteel
from cellgen.benchmarks.init_holes import initialize_holes
from cellgen.cells import StrutCell, build_strut_levelset, CellSectionType
from cellgen.sdf import normalize_levelset
from cellgen.utils import Region, min_mesh_size, element_centroids

def build_geometry(
        cell_left: StrutCell,
        cell_right: StrutCell,
        nx: int = 120,
        ny: int = 32,
        resolution=(32, 32),
        diameter: float = 0.1,
        center_holes=(4, 4),
        center_hole_radius: float = 0.05,
        center_void_factors: float | tuple[float, float] = 1.0,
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

    left_region = Region([-1.5, 0.0], [-0.5, 1.0], dim=2)
    right_region = Region([0.5, 0.0], [1.5, 1.0], dim=2)

    phi_left = build_strut_levelset(
        cell=cell_left, V1=V1, region=left_region, diameter=diameter
    )
    phi_right = build_strut_levelset(
        cell=cell_right, V1=V1, region=right_region, diameter=diameter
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
    center_hole_region = Region([-0.4, 0.1], [0.4, 0.9], dim=2)
    phi0 = initialize_holes(
        phi0,
        region=center_hole_region,
        holes=center_holes,
        void_factors=center_void_factors,
        radius=center_hole_radius,
    )
    phi0 = normalize_levelset(phi0, h_min=min_mesh_size(msh))

    rho_left = build_strut_density(cell=cell_left,V0=V0, region=left_region, diameter=diameter)
    rho_right = build_strut_density(cell=cell_right,V0=V0, region=right_region, diameter=diameter)
    rho0 = fem.Function(V0, name="rho0")
    rho0.x.array[:] = np.maximum(rho_left.x.array, rho_right.x.array)
    cell_cords = V0.tabulate_dof_coordinates()[:, :2]
    xc = cell_cords[:, 0]
    fill_mask_cell = (xc >= -0.5) & (xc <= 0.5) | (xc >= -1.55) & (xc <= -1.5) | (xc >= 1.5) & (xc <= 1.55)
    rho0.x.array[fill_mask_cell] = 1.0 # Force solid density in center and boundary strips.

    rho_arr_left, cord_l = cell_left.to_binary(diameter=diameter, resolution=resolution, section=CellSectionType.CIRCLE)
    rho_arr_right, cord_r = cell_right.to_binary(diameter=diameter, resolution=resolution, section=CellSectionType.CIRCLE)
    vf_left = np.mean(rho_arr_left)
    vf_right =np.mean(rho_arr_right)
    return msh, V0, V1, phi0, rho0, vf_left, vf_right


def initialize_cell_conn_2d(
        cell1,
        cell2,
        nx: int = 120,
        ny: int = 32,
        resolution=(32, 32),
        diameter: float = 0.1,
        center_holes=(3, 3),
        center_hole_radius: float = 0.03,
        center_void_factors: float | tuple[float, float] = 6.0,
):
    msh, V0, V1, phi0, rho0, vf1, vf2 = build_geometry(
        cell_left=cell1,
        cell_right=cell2,
        nx=nx,
        ny=ny,
        resolution=resolution,
        diameter=diameter,
        center_holes=center_holes,
        center_hole_radius=center_hole_radius,
        center_void_factors=center_void_factors,
    )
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

    # def periodic_slave(xx):
    #     return np.isclose(xx[1], 1.0, atol=1e-6)

    # def periodic_relation(xx):
    #     out_x = np.copy(xx)
    #     out_x[1] = xx[1] - 1.0
    #     return out_x

    # mpc = MultiPointConstraint(V2)
    # mpc.create_periodic_constraint_geometrical(
    #     V2,
    #     periodic_slave,
    #     periodic_relation,
    #     bcs,
    # )
    # mpc.finalize()
    
    y_facets = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[1], 0.0, atol=1e-6) | np.isclose(x[1], 1.0, atol=1e-6))
    y_dofs = fem.locate_dofs_topological(V2, 1, y_facets)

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
        vf
    )

def main():
    import os 
    os.chdir(os.path.dirname(__file__))
    import dolfinx
    from cellgen.cells.data import get_diamond_data_2d, get_face_center_strut_data_2d
    nodes_octet, grids_octet = get_diamond_data_2d()
    unit_region = Region([0.0, 0.0], [1.0, 1.0], dim=2)
    diamond_cell = StrutCell(points=nodes_octet, grid=grids_octet, region=unit_region)
    nodes_kelvin, grids_kelvin = get_face_center_strut_data_2d()
    face_center_cell = StrutCell(points=nodes_kelvin, grid=grids_kelvin, region=unit_region)
    mat, msh, V0, V1, V2, phi0, rho0, bcs, ds_load, design_mask, mpc, vf = initialize_cell_conn_2d(
        cell1=diamond_cell,
        cell2=face_center_cell,
        diameter=0.1
    )
    with dolfinx.io.XDMFFile(MPI.COMM_WORLD, "./exm_init/test_nom_2d.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(phi0)

if __name__ == "__main__":
    main()