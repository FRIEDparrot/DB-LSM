import gmsh
import numpy as np 
import os 

gmsh.initialize()
occ = gmsh.model.occ

def diamond(t=2/3):
    # build 2-D cell geometry 
    points  = np.array([
            [0.5,  0.0],
            [0.5 , 1/2* (1-t)],
            [0.0 , 1/2],
            [1/2*(1-t), 1/2],
            [1-1/2*(1-t), 1/2],
            [1,  1/2],
            [0.5, 1-1/2*(1-t)],
            [0.5,  1.0],
        ])
    grid = np.array([
        [0, 1],
        [1, 3],
        [1, 4],
        [2, 3],
        [4, 5],
        [3, 6],
        [4, 6],
        [6, 7],
    ])
    return points, grid

def rect_pivot(t=0.25):
    points = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [t, t],
        [1-t, t],
        [1-t, 1-t],
        [t, 1-t],
    ])
    grid = np.array([
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ])
    return points, grid

def create_cell_geometry(points, grid, radius=0.1, transition=(0.0, 0.0)):
    """
    Create lattice cell geometry from points and grid connections.
    
    Parameters:
    - points: np. array of shape (n, 2) containing point coordinates
    - grid: np.array of shape (m, 2) containing point indices for connections
    - radius: radius of circles at points and half-height of beam rectangles
    - offset:  (dx, dy) offset to translate the geometry
    
    Returns:  
    - final: resulting geometry tags after boolean operations
    """
    circle_tags = []
    beam_tags = []
    
    # Create filled circles (disks) at each point
    for i, p in enumerate(points):
        disk = occ.addDisk(p[0], p[1], 0, radius, radius)
        circle_tags.append(disk)
    
    # Create rectangles for each beam connection
    for i, line in enumerate(grid):
        p1 = points[line[0]]
        p2 = points[line[1]]
        
        # Calculate direction vector and length
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = np. sqrt(dx**2 + dy**2)
        
        # Normalize direction vector
        dx_norm = dx / length
        dy_norm = dy / length
        
        # Perpendicular vector (rotated 90 degrees) scaled by radius
        perp_x = -dy_norm * radius
        perp_y = dx_norm * radius
        
        # Create 4 corners of rectangle
        # Rectangle has width = length, height = 2*radius
        corner1 = occ. addPoint(p1[0] + perp_x, p1[1] + perp_y, 0)
        corner2 = occ.addPoint(p1[0] - perp_x, p1[1] - perp_y, 0)
        corner3 = occ.addPoint(p2[0] - perp_x, p2[1] - perp_y, 0)
        corner4 = occ.addPoint(p2[0] + perp_x, p2[1] + perp_y, 0)
        
        # Create lines forming the rectangle
        line1 = occ.addLine(corner1, corner2)
        line2 = occ. addLine(corner2, corner3)
        line3 = occ.addLine(corner3, corner4)
        line4 = occ.addLine(corner4, corner1)
        
        # Create curve loop and plane surface
        curve_loop = occ.addCurveLoop([line1, line2, line3, line4])
        surface = occ.addPlaneSurface([curve_loop])
        beam_tags.append(surface)
    
    # Create a rectangle at [0, 0, 1, 1] to define the domain 
    rect = occ. addRectangle(0, 0, 0, 1, 1)
    
    # Union all circles and beams
    all_beams_circles = [(2, tag) for tag in circle_tags + beam_tags]
    
    # Fuse all beam elements and circles together
    if len(all_beams_circles) > 1:
        fused_result = occ.fuse([all_beams_circles[0]], all_beams_circles[1:])
        fused_objects = fused_result[0]  # Extract the output dimTags
    else:
        fused_objects = all_beams_circles
    
    # Intersect with the bounding rectangle
    final_result = occ.intersect(fused_objects, [(2, rect)])
    final = final_result[0]  # Extract the output dimTags
    
    occ.synchronize()
    
    # Transform the geometry by offset if needed
    if transition != (0.0, 0.0):
        dx_offset, dy_offset = transition
        gmsh.model.occ.translate(final, dx_offset, dy_offset, 0)
        gmsh.model.occ.synchronize()
    return final

def create_conn_region(overlap=0.2, conn_region=0.5):
    assert conn_region > 0, "Connection region must be positive."
    assert np.abs(overlap) <= conn_region, \
        f"Abs of Overlap must be smaller than transition region, but got {overlap} >= {conn_region}"
    c = conn_region
    o = overlap
    
    points1, grid1 = diamond(t=2/3)
    points2, grid2 = rect_pivot(t=0.25)
    cell1 = create_cell_geometry(points1, grid1, radius=0.1, transition=(-1+o/2, 0.0))
    cell2 = create_cell_geometry(points2, grid2, radius=0.1, transition=(o/2, 0.0))
    conn_rect = occ.addRectangle(-c/2, 0, 0, c, 1)
    
    # Fuse all faces into a single surface
    final_model = occ.fuse(cell1 + cell2, [(2, conn_rect)])
    # Return only the fused geometry tags (first element of the result tuple)
    return final_model[0]
        
def mesh_geometry(mesh_size=0.05, filename="cell2d.msh"):
    """
    Mesh the current geometry and save to a file. 
    
    Parameters:
    - mesh_size: maximum mesh element size
    - filename: output mesh file name
    """
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
    
    cell_dim_tags = gmsh.model.getEntities(2)
    cell_tags = [tag for dim, tag in cell_dim_tags]
    
    cell_group_tag = None
    if cell_tags: 
        cell_group_tag = gmsh.model.addPhysicalGroup(2, cell_tags, 1)
    
    # Generate the mesh
    gmsh. model.mesh.generate(2)
    
    gmsh.write(filename)
    
    return cell_group_tag

def create_cell():
    output_dir = os.path.dirname(os.path.abspath(__file__))
    filename = os.path.join(output_dir, "cell2d.msh")
    points, grid = rect_pivot(t=1/4)
    create_conn_region(overlap=0.15, conn_region=0.4)
    mesh_geometry(mesh_size=0.025, filename=filename) 
    # Optional: open GUI to visualize
    gmsh.fltk.run()
    
    gmsh.finalize() 
    
def create_cell_extrude():
    output_dir = os.path.dirname(os. path.abspath(__file__))
    filename = os.path. join(output_dir, "cell2d_extrude.msh")
    
    # Create the connection region geometry
    fused_faces = create_conn_region(overlap=0.15, conn_region=0.4)
    gmsh.model.occ.synchronize()
    
    # Extrude symmetrically:  +5 in positive z, +5 in negative z (total 10 units)
    ext_positive = occ.extrude(fused_faces, 0, 0, 5)
    ext_negative = occ.extrude(fused_faces, 0, 0, -5) 
    gmsh.model.occ.synchronize()
    
    # Remove original 2D faces (needed for proper SDF calculation)
    occ.remove(fused_faces)
    gmsh.model.occ.synchronize()
    
    # Extract volume tags from extrusion results
    # ext_positive and ext_negative return lists of dimTags
    # Filter for 3D volumes (dimension 3)
    volumes_pos = [dt for dt in ext_positive if dt[0] == 3]
    volumes_neg = [dt for dt in ext_negative if dt[0] == 3]
    
    # Fuse the two extruded volumes into a single solid
    if volumes_pos and volumes_neg: 
        final_volume = occ.fuse(volumes_pos, volumes_neg)
        gmsh.model.occ.synchronize()
    
    mesh_geometry(mesh_size=0.15, filename=filename) 
    
    # Optional: open GUI to visualize
    gmsh.fltk.run()
    gmsh.finalize() 
    
if __name__ == "__main__":
    # create_cell()
    create_cell_extrude()
    