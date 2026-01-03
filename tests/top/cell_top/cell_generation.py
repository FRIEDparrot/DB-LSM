import meshio
from microgen.shape.strut_lattice import (
    Diamond, 
    Octahedron,
    OctetTruss,
    Cubic,
    Cuboctahedron,
)
import cadquery as cq
import gmsh 
import os
import numpy as np
from cellgen.utils import build_affine_mat


os.chdir(os.path.dirname(__file__))

model = gmsh.model 
occ = model.occ
mehsfield = model.mesh.field

# =============== PHYSICAL GROUP DEFINITION ============================== 
VOLUMES_SOLID = 1 
TOP_FACES = 2
BOTTOM_FACES = 3
RIGHT_SYM_FACES = 4
LEFT_SYM_FACES = 5
FRONT_SYM_FACES = 6
BACK_SYM_FACES = 7
OTHER_FACES = 8


"""
Example for applying compression for 3 lattice cells
"""

def construct_geometry(filename="cell_conn.step", cell_size=1.0):
    """Generate a geometry with two different lattice cells and a box in between.

    Args:
        cell_size (float, optional): _description_. Defaults to 1.0.

    Returns:
        _type_: _description_
    """
    cell1 = OctetTruss(strut_radius=0.1, cell_size=cell_size, strut_joints=True)
    cell_cad_1 = cq.Workplane(obj=cell1.generate())
    cq.exporters.export(cell_cad_1, "cell_top.step")
    
    cell_2 = Cuboctahedron(strut_radius=0.1, cell_size=cell_size, strut_joints=True)
    cell_cad_2 = cq.Workplane(obj=cell_2.generate())
    cq.exporters.export(cell_cad_2, "cell_bottom.step") 
    
    mid_box = cq.Workplane().box(cell_size, cell_size, cell_size, centered=True)
    
    # Translate cells to their positions
    cell_cad_1 = cell_cad_1.translate((0, 0, cell_size))
    mid_box_positioned = mid_box
    cell_cad_2 = cell_cad_2.translate((0, 0, -cell_size))
    
    # Union all parts together
    combined = cell_cad_1.union(mid_box_positioned).union(cell_cad_2)
    
    # Export to mesh file
    cq.exporters.export(combined, filename)
    
    print("Geometry exported to file:", filename) 
    return filename

def locate_symmetric_surface(all_faces, cell_size=1.0, tol=0.01):
    """
    Locate symmetric face pairs for periodic boundary conditions.
    Returns face pairs efficiently using sorting instead of pairwise comparison.
    """
    def calculate_mass_center(bbox):
        xmin, ymin, zmin, xmax, ymax, zmax = bbox
        x = (xmin + xmax) / 2
        y = (ymin + ymax) / 2
        z = (zmin + zmax) / 2   
        return np.array([x, y, z])
    
    all_faces = model.getEntities(2) 
    
    # Store faces with their centers for efficient pairing
    faces_with_centers = {
        "front" : [],  # +y
        "back"  : [],  # -y
        "left"  : [],  # -x
        "right" : [],  # +x
    }
    
    result_group = {
        "top" : [],  # top face in +z direction to apply compression 
        "bottom" : [],  # bottom face in -z direction to apply fixed constraint 
        "sym_x": ([], []),   # [(face1, face2), ...] pairs of left/right faces
        "sym_y": ([], []),   # [(face1, face2), ...] pairs of front/back faces
        "others": [],  # other faces not involved in periodic BCs
    }
    
    for (dim, tag) in all_faces:
        bbox = model.getBoundingBox(dim, tag)
        center = calculate_mass_center(bbox)
        
        if np.isclose(center[2], cell_size * 1.5, atol=tol):
            result_group["top"].append(tag)
        elif np.isclose(center[2], -cell_size * 1.5, atol=tol):
            result_group["bottom"].append(tag)
        elif np.isclose(center[1], cell_size * 0.5, atol=tol):
            faces_with_centers["front"].append((tag, center))
        elif np.isclose(center[1], -cell_size * 0.5, atol=tol):
            faces_with_centers["back"].append((tag, center))
        elif np.isclose(center[0], cell_size * 0.5, atol=tol):
            faces_with_centers["right"].append((tag, center)) 
        elif np.isclose(center[0], -cell_size * 0.5, atol=tol):
            faces_with_centers["left"].append((tag, center))
        else:
            result_group["others"].append(tag)
            
    # Pair symmetric faces efficiently using sorting
    # For x-direction (left/right): sort by (y, z) coordinates
    faces_with_centers["left"].sort(key=lambda item: (item[1][1], item[1][2]))
    faces_with_centers["right"].sort(key=lambda item: (item[1][1], item[1][2]))
    
    assert len(faces_with_centers["left"]) == len(faces_with_centers["right"]), \
        "Mismatched left and right faces"
    
    for left_face, right_face in zip(faces_with_centers["left"], faces_with_centers["right"]):
        left_tag, left_center = left_face
        right_tag, right_center = right_face
        # Verify that y and z coordinates match (symmetric pair)
        if np.allclose(left_center[[1, 2]], right_center[[1, 2]], atol=tol):
            result_group["sym_x"][0].append(right_tag)
            result_group["sym_x"][1].append(left_tag)
        
    # For y-direction (front/back): sort by (x, z) coordinates
    faces_with_centers["front"].sort(key=lambda item: (item[1][0], item[1][2]))
    faces_with_centers["back"].sort(key=lambda item: (item[1][0], item[1][2]))
    
    assert len(faces_with_centers["front"]) == len(faces_with_centers["back"]), \
        "Mismatched front and back faces"
    
    for front_face, back_face in zip(faces_with_centers["front"], faces_with_centers["back"]):
        front_tag, front_center = front_face
        back_tag, back_center = back_face
        # Verify that x and z coordinates match (symmetric pair)
        if np.allclose(front_center[[0, 2]], back_center[[0, 2]], atol=tol):
            result_group["sym_y"][0].append(front_tag)
            result_group["sym_y"][1].append(back_tag)
            
    return result_group

def create_periodic_lattice_mesh(
    filename="cell_conn.step", 
    output_filename="cell_conn.msh",
    cell_size=1.0,
    mesh_size=0.1,
):
    gmsh.initialize()
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
    gmsh.model.add("lattice_compression")
    
    # import step geometry
    occ.importShapes(filename)
    occ.synchronize()
    
    volumes = []
    for vol, vol_tag in gmsh.model.getEntities(3) :
        volumes.append(vol_tag)
    
    # create the physical groups
    solid = model.addPhysicalGroup(3, volumes, tag=VOLUMES_SOLID, name="Solid Domain")
    
    all_faces = model.getEntities(2)
    faces = locate_symmetric_surface(all_faces, cell_size=cell_size)  # locate the key faces 
    model.addPhysicalGroup(2, faces["top"], tag=TOP_FACES, name="Top Face")
    model.addPhysicalGroup(2, faces["bottom"], tag=BOTTOM_FACES, name="Bottom Face")
    model.addPhysicalGroup(2, faces["sym_x"][0], tag=RIGHT_SYM_FACES, name="Right Symmetric Faces")
    model.addPhysicalGroup(2, faces["sym_x"][1], tag=LEFT_SYM_FACES, name="Left Symmetric Faces")
    model.addPhysicalGroup(2, faces["sym_y"][0], tag=FRONT_SYM_FACES, name="Front Symmetric Faces")
    model.addPhysicalGroup(2, faces["sym_y"][1], tag=BACK_SYM_FACES, name="Back Symmetric Faces")
    model.addPhysicalGroup(2, faces["others"], tag=OTHER_FACES, name="Other Faces")
    
    # apply periodic constraints in x and y directions (multiple faces per side supported)
    master_right, slave_left = [], []
    if faces["sym_x"]:
        master_right = faces["sym_x"][0]
        slave_left = faces["sym_x"][1]
        # model.mesh.setPeriodic(2, master_right, slave_left, build_affine_mat(cell_size, 0, 0))
        
    master_front, slave_back = [], []
    if faces["sym_y"]:
        master_front = faces["sym_y"][0]
        slave_back = faces["sym_y"][1]
        # model.mesh.setPeriodic(2, master_front, slave_back, build_affine_mat(0, cell_size, 0))
    
    model.mesh.generate(3)
    gmsh.write(output_filename)
    msh = meshio.read(output_filename)
    meshio.write(output_filename, msh, file_format="gmsh22")  # overwrite to ensure compatibility
    gmsh.finalize()
    
    periodic_bc_map = {
        "x": {
            "master": master_right,
            "slave": slave_left,
            "translation": (cell_size, 0.0, 0.0),
        },
        "y": {
            "master": master_front,
            "slave": slave_back,
            "translation": (0.0, cell_size, 0.0),
        },
    }
    return output_filename, faces, periodic_bc_map
    
if __name__ == "__main__": 
    construct_geometry()
    # output_mesh, face_groups, periodic_map = create_periodic_lattice_mesh()
    #print("Generated mesh file:", output_mesh)
    #print("Face groups identified for boundary conditions:", face_groups)
    # print("Periodic boundary condition mapping:", periodic_map)
    print("Lattice compression geometry and mesh generation complete.")


"""
Face groups identified for boundary conditions:
{'top': [20], 'bottom': [63], 'sym_x': ([4, 54], [38, 58]), 'sym_y': ([57, 18], [52, 16]), 'others': [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 53, 55, 56, 59, 60, 61, 62]}
Periodic boundary condition mapping: 
{'x': {'master': [4, 54], 'slave': [38, 58], 'translation': (1.0, 0.0, 0.0)}, 'y': {'master': [57, 18], 'slave': [52, 16], 'translation': (0.0, 1.0, 0.0)}} 
"""
