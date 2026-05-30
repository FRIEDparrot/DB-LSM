import numpy as np
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from dolfinx_mpc import MultiPointConstraint

from cellgen.materials import StructuralSteel
from cellgen.benchmarks.init_holes import initialize_holes
from cellgen.cells import StrutCell, build_strut_levelset, CellSectionType
from cellgen.sdf import normalize_levelset
from cellgen.utils import Region, min_mesh_size, element_centroids


def build_geometry(
        cell_left: StrutCell,
        cell_right: StrutCell,
        nx: int = 86,
        ny: int = 28,
        nz: int = 28,
        resolution=(28, 28, 28),
        diameter: float = 0.1,
        center_holes=(4, 4, 4),
        center_hole_radius: float = 0.05,
        center_void_factors: float | tuple[float, float] = 1.0,
):
    target_region = Region([-1.55, 0.0, 0.0], [1.55, 1.0, 1.0], dim=3)
    msh = mesh.create_box(
        MPI.COMM_WORLD,
        list(np.stack(target_region.corners)),
        [nx, ny, nz],
        cell_type=mesh.CellType.hexahedron,
    )
    V1 = fem.functionspace(msh, ("CG", 1))
    V0 = fem.functionspace(msh, ("DG", 0))

    left_region = Region([-1.5, 0.0, 0.0], [-0.5, 1.0, 1.0], dim=3)
    right_region = Region([0.5, 0.0, 0.0], [1.5, 1.0, 1.0], dim=3)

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
    center_hole_region = Region([-0.45, 0.05, 0.05], [0.45, 0.95, 0.95], dim=3)
    phi0 = initialize_holes(
        phi0,
        region=center_hole_region,
        holes=center_holes,
        void_factors=center_void_factors,
        radius=center_hole_radius,
    )
    phi0 = normalize_levelset(phi0, h_min=min_mesh_size(msh))

    phi_dg0 = fem.Function(V0, name="phi0_dg0")
    phi_dg0.interpolate(phi0)
    rho0 = fem.Function(V0, name="rho0")
    rho0.x.array[:] = (phi_dg0.x.array >= 0.0).astype(np.float64)  # build from > 0 part

    rho_arr_left, cord_l = cell_left.to_binary(diameter=diameter, resolution=resolution, section=CellSectionType.CIRCLE)
    rho_arr_right, cord_r = cell_right.to_binary(diameter=diameter, resolution=resolution, section=CellSectionType.CIRCLE)
    vf_left = np.mean(rho_arr_left)
    vf_right =np.mean(rho_arr_right)
    return msh, V0, V1, phi0, rho0, vf_left, vf_right

def initialize_cell_conn_3d(
    cell1,
    cell2,
    nx: int = 80,
    ny: int = 28,
    nz: int = 28,
    resolution=(40, 40, 40),
    diameter: float = 0.1,
    center_holes=(3, 3, 3),
    center_hole_radius: float = 0.08,
    center_void_factors: float | tuple[float, float] = 1.8,
):
    msh, V0, V1, phi0, rho0, vf1, vf2 = build_geometry(
        cell_left=cell1,
        cell_right=cell2,
        nx=nx,
        ny=ny,
        nz=nz,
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

    fixed_facets = mesh.locate_entities_boundary(msh, 2, fixed_bnd)
    fixed_dofs = fem.locate_dofs_topological(V2, 2, fixed_facets)
    fixed_bc = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0, 0.0)), fixed_dofs, V2) 

    load_boundary = mesh.locate_entities_boundary(msh, 2, load_bnd)
    ds_load = ufl.Measure(
        "ds",
        domain=msh,
        subdomain_data=mesh.meshtags(
            msh,
            2,
            load_boundary,
            np.full(len(load_boundary), 1, dtype=np.int32),
        ),
        subdomain_id=1,
    )

    def periodic_slave_y(xx):
        # exclude edges/corners to avoid over-constraining
        return np.isclose(xx[1], 1.0, atol=1e-3) & ~np.isclose(xx[2], 0.0, atol=1e-3) &~np.isclose(xx[2], 1.0, atol=1e-3)

    def periodic_relation_y(xx):
        out_x = np.copy(xx)
        out_x[1] = xx[1] - 1.0
        return out_x

    def periodic_slave_z(xx):
        # exclude edges/corners to avoid over-constraining
        return np.isclose(xx[2], 1.0, atol=1e-3) & ~np.isclose(xx[1], 0.0, atol=1e-3) &~np.isclose(xx[1], 1.0, atol=1e-3)

    def periodic_relation_z(xx):
        out_x = np.copy(xx)
        out_x[2] = xx[2] - 1.0
        return out_x
    
    def periodic_slave_edge_y1z1(xx):
        return np.isclose(xx[1], 1.0, atol=1e-3) & np.isclose(xx[2], 1.0, atol=1e-3)

    def periodic_slave_edge_y0z1(xx):
        return np.isclose(xx[1], 0.0, atol=1e-3) & np.isclose(xx[2], 1.0, atol=1e-3)
    
    def periodic_slave_edge_y1z0(xx):
        return np.isclose(xx[1], 1.0, atol=1e-3) & np.isclose(xx[2], 0.0, atol=1e-3)

    def periodic_relation_edge1(xx):
        out_x = np.copy(xx)
        out_x[1] = xx[1] - 1.0
        out_x[2] = xx[2] - 1.0
        return out_x
    
    def periodic_relation_edge2(xx):
        out_x = np.copy(xx)
        out_x[1] = xx[1] - 0.0
        out_x[2] = xx[2] - 1.0
        return out_x
    
    def periodic_relation_edge3(xx):
        out_x = np.copy(xx)
        out_x[1] = xx[1] - 1.0
        out_x[2] = xx[2] - 0.0
        return out_x
    
    bcs = [fixed_bc]
    mpc = MultiPointConstraint(V2)
    mpc.create_periodic_constraint_geometrical(
        V2,
        periodic_slave_y,
        periodic_relation_y,
        bcs,
    )
    mpc.create_periodic_constraint_geometrical(
        V2,
        periodic_slave_z,
        periodic_relation_z,
        bcs,
    )
    mpc.create_periodic_constraint_geometrical(
        V2,
        periodic_slave_edge_y1z1,
        periodic_relation_edge1,
        bcs,
    )
    mpc.create_periodic_constraint_geometrical(
        V2,
        periodic_slave_edge_y0z1,
        periodic_relation_edge2,
        bcs,
    )
    mpc.create_periodic_constraint_geometrical(
        V2,
        periodic_slave_edge_y1z0,
        periodic_relation_edge3,
        bcs,
    )
    # On y=0 and y=1 faces: no displacement in y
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
        vf
    )

def main():
    import os 
    os.chdir(os.path.dirname(__file__))
    import dolfinx
    from cellgen.cells.data import get_star_cube_data, get_kelvin_data
    nodes_star_cube, grids_star_cube = get_star_cube_data()
    unit_region = Region([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], dim=3)
    Octet_Cell = StrutCell(points=nodes_star_cube, grid=grids_star_cube, region=unit_region)
    nodes_kelvin, grids_kelvin = get_kelvin_data()
    Kelvin_Cell = StrutCell(points=nodes_kelvin, grid=grids_kelvin, region=unit_region)
    mat, msh, V0, V1, V2, phi0, rho0, bcs, ds_load, design_mask, mpc, vf = initialize_cell_conn_3d(
        cell1=Octet_Cell,
        cell2=Kelvin_Cell,
        diameter=0.15,
        nx=126,
        ny=40,
        nz=40,
        center_holes=(5, 5, 5),
        center_hole_radius= 0.04,
        center_void_factors=2.0
    )
    from cellgen.sdf import normalize_levelset 
    from cellgen.utils import node_mask_from_elem_mask
    design_mask_fn = fem.Function(V0, name="design_mask")
    design_mask_fn.x.array[:] = design_mask.astype(np.float64)
    nodal_mask = node_mask_from_elem_mask(V1, design_mask, strict=True)
    nodal_mask_fn = fem.Function(V1, name="nodal_mask")
    nodal_mask_fn.x.array[:] = nodal_mask.astype(np.float64)
    
    with dolfinx.io.XDMFFile(MPI.COMM_WORLD, "./exm_init/3d_cell_conn.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(phi0, 0.0)
        xdmf.write_function(nodal_mask_fn)
        xdmf.write_function(design_mask_fn)
            
if __name__ == "__main__":
    main()