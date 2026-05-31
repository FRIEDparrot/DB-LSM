import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh, io
import ufl

from cellgen.materials import StructuralSteel
from cellgen.benchmarks.init_holes import initialize_holes
from cellgen.sdf import normalize_levelset
from cellgen.utils import Region, element_centroids, min_mesh_size

"""
Complex 3d alcoa bracket benchmark problem. 
"""

def locate_bolt_ring(xx: np.array, centers:list=[(0.05, 0.05), (0.05, -0.05), (0.25, 0.05), (0.25, -0.05)], inner_diameter=0.04, outer_diameter=0.07, thickness=0.04):
    in_ring = np.zeros(xx.shape[1], dtype=bool) 
    for center in centers:
        dist = np.sqrt((xx[0] - center[0])**2 + (xx[1] - center[1])**2)
        in_current_ring = (dist > inner_diameter/2) & (dist < outer_diameter/2) & (0 <= xx[2]) & (xx[2] <= thickness)
        in_ring = in_ring | in_current_ring
    return in_ring

def locate_bolt_hole(xx: np.array, hole_xy:list=[(0.05, 0.05), (0.05, -0.05), (0.25, 0.05), (0.25, -0.05)], diameter=0.04):
    in_holes = np.zeros(xx.shape[1], dtype=bool) 
    for hole in hole_xy:
        hole_x, hole_y = hole 
        in_current_hole = ((xx[0, ] - hole_x)**2 + (xx[1] - hole_y)**2) < (diameter/2)**2 
        in_holes = in_holes | in_current_hole 
    return in_holes 

def locate_top_left(xx: np.array):
    return ((xx[0] <= 0.2) & (xx[2] > 0.2)) |  (xx[0] > 0.2)  & ((xx[0] - 0.2) < (xx[2] - 0.2))

def locate_load_column_ring(xx: np.array, center=(0.7, 0, 0.1), inner_diameter=0.1, outer_diameter=0.2, thickness=0.12):
    """
    This ring is on the xz plane 
    """
    dist = np.sqrt((xx[0] - center[0])**2 + (xx[2] - center[2])**2)
    in_ring = ((dist > inner_diameter/2) & (dist < outer_diameter/2) & (np.abs(xx[1]) <= thickness/2))
    return in_ring

def locate_load_column_inside(xx: np.array, center=(0.7, 0, 0.1), diameter=0.1, thickness=0.12):
    dist = np.sqrt((xx[0] - center[0])**2 + (xx[2] - center[2])**2)
    in_column = (dist < diameter/2) & (np.abs(xx[1]) <= thickness/2)
    return in_column

def locate_exclude_wedge(xx: np.array):
    """
    triangle wedge with a blend on the top 
    """
    in_triangle_wedge = (xx[0] > 0.3) & (xx[0] < 0.68) & (xx[0] - 0.3 > xx[2])
    
    cx = 0.64
    cz = 0.38 - 0.04 / np.tan(np.radians(45 /2)) 
    in_blend_circle = (xx[0] - cx) ** 2 + (xx[2] - cz) ** 2 < 0.04 ** 2 
    
    outside_blend = ~in_blend_circle & (xx[2] > cz) & ((xx[0] - cx) + (xx[2] - cz) > 0)
    # subtract the outside blend region from the triangle wedge to get the inside blend region
    inside_triangle_with_blend = in_triangle_wedge & ~outside_blend  
    return inside_triangle_with_blend 

def locate_void_near_column(xx: np.array):
    """
    extrude from 3.5 to both sides to create a 7mm load connector 
    """
    side_void = (xx[0] > 0.6) & (xx[2] < 0.25) & (np.abs(xx[1]) > 0.035)
    bottom_void = (xx[0] > 0.6) & (xx[2] < 0.1) 
    right_btm_void = side_void | bottom_void
    return right_btm_void

# ===================== ALL "locate" function except this locates the non-design region, this one locates the load ring band where we want to apply the distributed load =========================
def locate_load_ring_band(
    xx: np.array,
    center=(0.7, 0, 0.1),
    diameter=0.1,
    thickness=0.12,
    band_thickness=0.02,
):
    inner_radius = diameter / 2
    dist = np.sqrt((xx[0] - center[0])**2 + (xx[2] - center[2])**2)
    return (
        (dist >= inner_radius)
        & (dist <= inner_radius + band_thickness)
        & (np.abs(xx[1]) <= thickness / 2)
    )

"""
ALCOA aircraft bracket 3d benchmark topology optimization problem.
============================================
Initialize the problem to be solved by DBLSM 
"""
def initialize_alcoa_bracket_3d(
    elx: int = 80, 
    ely: int = 30, 
    elz: int = 50,
    L: float = 0.8,
    W: float = 0.2,
    H: float = 0.5,
):
    mat = StructuralSteel
    msh = mesh.create_box(MPI.COMM_WORLD, 
        [[0.0, -W/2, 0], [L, W/2, H]], 
        [elx, ely, elz], 
    mesh.CellType.hexahedron)

    msh.topology.create_connectivity(3, 3)
    V0 = fem.functionspace(msh, ("DG", 0))
    V1 = fem.functionspace(msh, ("Lagrange", 1))
    V2 = fem.functionspace(msh, ("P", 1, (msh.geometry.dim, )))
    phi0 = fem.Function(V1) 
    phi0.x.array[:] = 1 
    hole_region = Region([0.0, -W/2, 0], [L, W/2, H], dim=3)
    initialize_holes(phi0, region=hole_region, holes=(13, 4, 8), radius=0.015,  void_factors=(2.0, 1.0, 1.0)) 
    
    elem_cords = element_centroids(msh)
    coords = V1.tabulate_dof_coordinates()
    
    # fix all the nodes on the  elements in the weld ring to be solid
    fixed_elems = mesh.locate_entities(msh, 3, locate_bolt_ring)   # locate the entities first 
    fixed_dofs = fem.locate_dofs_topological(V2, 3, fixed_elems)         # then get the dofs associated with those entities 
    bc = fem.dirichletbc(fem.Constant(msh,(0.0, 0.0, 0.0)), fixed_dofs, V2)  # 
    bcs = [bc]
    
    # ============== construct level-set function phi ================  
    in_bolt_hole_idx = np.array(locate_bolt_hole(coords.T), dtype=bool)
    bolt_ring_idx = np.array(locate_bolt_ring(coords.T), dtype=bool)
    top_left_void = np.array(locate_top_left(coords.T), dtype=bool) 
    triangle_void =  np.array(locate_exclude_wedge(coords.T), dtype=bool)
    right_btm_void = np.array(locate_void_near_column(coords.T), dtype=bool) 
    load_ring_solid = np.array(locate_load_column_ring(coords.T), dtype=bool)
    load_ring_void = np.array(locate_load_column_inside(coords.T), dtype=bool)

    phi0.x.array[in_bolt_hole_idx] = -1 
    phi0.x.array[bolt_ring_idx] = 1   # solid on the bolt ring to ensure the bolt holes are well defined
    phi0.x.array[top_left_void] = -1
    phi0.x.array[right_btm_void] = -1
    phi0.x.array[triangle_void] = -1
    phi0.x.array[load_ring_solid] = 1
    phi0.x.array[load_ring_void] = -1

    # ===================== locate design mask ========================= 
    design_mask = np.ones(len(elem_cords), dtype=bool)
    in_hole_elems = np.array(locate_bolt_hole(elem_cords.T), dtype=bool)
    in_bolt_ring = np.array(locate_bolt_ring(elem_cords.T), dtype=bool)
    top_left_void_elems = np.array(locate_top_left(elem_cords.T), dtype=bool)
    triangle_void_elems = np.array(locate_exclude_wedge(elem_cords.T), dtype=bool)
    right_btm_void_elems = np.array(locate_void_near_column(elem_cords.T), dtype=bool) 
    load_ring_elems = np.array(locate_load_column_ring(elem_cords.T), dtype=bool)
    load_ring_inside_elems = np.array(locate_load_column_inside(elem_cords.T), dtype=bool)
    
    design_mask[
        in_hole_elems | top_left_void_elems | triangle_void_elems | right_btm_void_elems | load_ring_elems| load_ring_inside_elems | in_bolt_ring
    ] = False

    # ============== locate load region =====================
    load_cells = mesh.locate_entities(msh, 3, locate_load_ring_band)
    load_cell_tag = mesh.meshtags(
        msh, 3, load_cells,
        np.full(load_cells.shape[0], 1, dtype=np.int32)
    )
    dx_load = ufl.Measure("dx", domain=msh, subdomain_data=load_cell_tag, subdomain_id=1)

    # Apply a resultant force over the tagged load-ring volume.
    total_force = np.array((1e4 * np.sqrt(2)/2, 0.0, -1e4 * np.sqrt(2)/2), dtype=np.float64)   # 10KN force towards positive x direction
    load_volume_local = fem.assemble_scalar(fem.form(1.0 * dx_load))
    load_volume = msh.comm.allreduce(load_volume_local, op=MPI.SUM)
    if load_volume <= 0.0:
        raise ValueError("Tagged ALCOA load region is empty; cannot distribute load.")
    body_force = fem.Constant(msh, tuple(total_force / load_volume)) 

    return mat, msh, V0, V1, V2, phi0, bcs, body_force, dx_load, design_mask



if __name__ == "__main__":
    import os
    os.chdir(os.path.dirname(__file__))
    mat, msh, V0, V1, V2, phi0, bcs, body_force, dx_load, design_mask = initialize_alcoa_bracket_3d()
    phi0.name = "phi0"
    elem_mask = fem.Function(V0)
    elem_mask.x.array[:] = design_mask.astype(np.float64)
    elem_mask.name = "design_mask" 

    with io.XDMFFile(MPI.COMM_WORLD, "exm_init/alcoa_bracket_3d_initial.xdmf", "w") as xdmf:
        xdmf.write_mesh(phi0.function_space.mesh)
        xdmf.write_function(phi0)
        xdmf.write_function(elem_mask)
