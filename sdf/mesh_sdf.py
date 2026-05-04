import trimesh
import numpy as np
from scipy.ndimage import distance_transform_edt
from sklearn.neighbors import KDTree
import time
import mesh_to_sdf
import gmsh

"""
IO module, loading mesh from gmsh file and computing SDF.
"""

def load_mesh_from_file(mesh_file: str) -> tuple[trimesh.Trimesh, dict]:
    """
    Load a mesh from file using gmsh and extract boundary.
    
    Args:
        mesh_file: Path to mesh file (.msh, .step, .stl, etc.)
    
    Returns:
        mesh: trimesh.Trimesh object
        info: dict with mesh information (vertices, faces, boundary info)
    """
    # Initialize gmsh
    gmsh.initialize()
    gmsh.open(mesh_file)
    
    # Get nodes
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    vertices = coords.reshape(-1, 3)
    
    # Get surface triangles (dimension 2 = surfaces)
    elem_types, elem_tags, node_tags_per_elem = gmsh.model.mesh.getElements(2)
    
    faces = []
    boundary_faces = []
    
    for i, elem_type in enumerate(elem_types):
        if elem_type == 2:  # Triangle element type
            nodes = node_tags_per_elem[i].reshape(-1, 3) - 1  # Convert to 0-indexed
            faces.append(nodes)
            boundary_faces.append(nodes)
    
    # Create trimesh object
    if faces:
        faces = np.vstack(faces).astype(int)
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    else:
        gmsh.finalize()
        raise ValueError("No triangular faces found in mesh file")
    
    # Get boundary information
    boundary_entities = gmsh.model.getBoundary(gmsh.model.getEntities(2), oriented=False)
    
    info = {
        'num_vertices': len(vertices),
        'num_faces': len(faces),
        'num_boundary_entities': len(boundary_entities),
        'is_watertight': mesh.is_watertight,
        'volume': mesh.volume if mesh.is_watertight else None,
        'bounds': mesh.bounds
    }
    gmsh.finalize()
    return mesh, info


def get_mesh_bounds(mesh: trimesh.Trimesh, mesh_padding: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """
    Get mesh bounding box with padding.
    
    Args:
        mesh: trimesh.Trimesh object
        mesh_padding: padding factor for bounding box
    
    Returns:
        min_xyz: minimum coordinates
        max_xyz: maximum coordinates
    """
    bounds = mesh.bounds
    min_xyz, max_xyz = bounds
    diff = max_xyz - min_xyz
    min_xyz = min_xyz - mesh_padding * diff
    max_xyz = max_xyz + mesh_padding * diff
    return min_xyz, max_xyz


def get_mesh_samples(mesh: trimesh.Trimesh, resolution: int = 32, points_padding: int = 0, mesh_padding: float = 0.01) -> np.ndarray:
    """
    Get samples on the mesh surface for SDF approximation.
    
    Args:        
        mesh: trimesh.Trimesh watertight mesh        
        resolution: grid resolution per axis       
        points_padding: extra grid points padding
        mesh_padding: bbox padding factor    
    
    Returns:        
        query_points: (N,3) np.float32 array of query points
    """
    min_xyz, max_xyz = get_mesh_bounds(mesh, mesh_padding)
    
    if isinstance(resolution, int):
        resolution = tuple([resolution] * 3)
    assert len(resolution) == 3, "Resolution must be an int or a tuple of three ints."
    xs = np.linspace(min_xyz[0], max_xyz[0], resolution[0] + 2 * points_padding)
    ys = np.linspace(min_xyz[1], max_xyz[1], resolution[1] + 2 * points_padding)
    zs = np.linspace(min_xyz[2], max_xyz[2], resolution[2] + 2 * points_padding)
    grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing='ij')
    query_points = np.vstack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()]).T  # (N,3)
    return query_points


def sdf_grid_from_mesh(mesh: trimesh.Trimesh,
                       resolution: int = 32,
                       padding: float = 0.01) -> tuple[np.ndarray, dict]:
    """
    Convert a mesh and compute its signed distance function (SDF).
    
    Args:
        mesh: trimesh.Trimesh watertight mesh
        resolution: grid resolution per axis
        padding: bbox padding factor
    
    Returns:
        sdf_volume: (resolution, resolution, resolution) SDF values
        info: dict with computation information
    
    CPU method (used for coarse mesh)
    """
    query_points = get_mesh_samples(mesh, resolution, mesh_padding=padding)
    
    # compute SDF values at the query points
    sdf_vals = mesh_to_sdf.mesh_to_sdf(mesh,
                                       query_points=query_points,
                                       scan_resolution=resolution,
                                       surface_point_method="scan",
                                       sign_method="normal")
    sdf_volume = sdf_vals.reshape((resolution, resolution, resolution))
    
    return sdf_volume, {
        'method': 'cpu_mesh_to_sdf',
        'surface_samples': len(query_points),
        'sign_reliable': True
    }
