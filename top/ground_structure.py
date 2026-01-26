import numpy as np 
from typing import Optional, Set, Tuple, List
from collections import defaultdict

"""
Ground structure method for optimize the connection for strut cell structure.
"""
def create_connection_level(
    level: int = 3, 
    delta_theta: float = 0.0,
    dim: int = 2
) -> np.ndarray:
    r"""Create connection levels for ground structure.

    Args:
        level (int, optional): Maximum connection level. Defaults to 3.
        delta_theta (float, optional): Minimum angle increment in degrees. Defaults to 3.0.
        dim (int, optional): Dimension of the structure (2 or 3). Defaults to 2.
    
    Returns:
        np.ndarray: Array of shape (n, dim) containing [Δx, Δy] or [Δx, Δy, Δz] connection vectors.
                   Only includes connections with unique angles (within delta_theta tolerance).
                   
    Note:
        - 2D: Only generates connections with y >= 0 (θ ∈ [0°, 180°))
        - 3D: Only generates connections with z > 0, and for z=0 plane, only x >= 0 (θ ∈ [0°, 180°))
    """
    if dim not in [2, 3]:
        raise ValueError("dim must be 2 or 3")
    
    connections = []
    angles = []
    
    def try_add_connection_2d(dx, dy):
        """Add 2D connection if angle is unique and y >= 0."""
        if dy < 0:
            return
        if dy == 0 and dx < 0:  # For horizontal connections, only keep dx >= 0
            return
        
        angle = np.arctan2(dy, dx) * 180 / np.pi  # Will be in [0, 180] due to y >= 0
        
        # Check if angle is unique
        if not angles or not np.any(np.isclose(angle, angles, atol=delta_theta)):
            angles.append(angle)
            connections.append([dx, dy])
    
    def try_add_connection_3d(dx, dy, dz):
        """Add 3D connection if angle is unique, with symmetry constraints."""
        # Only create upper hemisphere (z > 0) and equatorial plane with x >= 0
        if dz < 0:
            return
        if dz == 0:  # Equatorial plane
            if dy < 0:
                return
            if dy == 0 and dx < 0:  # For z=0, y=0, only keep dx >= 0
                return
        
        r = np.sqrt(dx**2 + dy**2 + dz**2)
        if r < 1e-10:
            return
        
        # Spherical angles
        theta = np.arctan2(dy, dx) * 180 / np.pi  # [-180, 180]
        if theta < 0:
            theta += 360  # [0, 360)
        phi = np.arccos(dz / r) * 180 / np.pi  # [0, 180]
        
        # Check if direction is unique using angular distance
        is_unique = True
        for prev_theta, prev_phi in angles:
            # Simple angular distance in spherical coordinates
            d_theta = min(abs(theta - prev_theta), 360 - abs(theta - prev_theta))
            d_phi = abs(phi - prev_phi)
            
            if d_theta < delta_theta and d_phi < delta_theta:
                is_unique = False
                break
        
        if is_unique:
            angles.append((theta, phi))
            connections.append([dx, dy, dz])
    
    if dim == 2:
        # Generate 2D connections: only y >= 0 hemisphere
        for le in range(1, level + 1):
            for i in range(-le, le + 1):
                # Only top half (y >= 0)
                try_add_connection_2d(i, le)
            
            # For vertical edges (y in [0, le)), both left and right
            for j in range(0, le):
                try_add_connection_2d(le, j)
                try_add_connection_2d(-le, j)
    
    else:  # dim == 3
        # Generate 3D connections: only z >= 0 hemisphere
        for le in range(1, level + 1):
            # Top face (z = le > 0): all points
            for i in range(-le, le + 1):
                for j in range(-le, le + 1):
                    try_add_connection_3d(i, j, le)
            
            # Equatorial faces (z in [0, le))
            for k in range(0, le):
                # Front face (y = le, z = k)
                for i in range(-le, le + 1):
                    try_add_connection_3d(i, le, k)
                
                # Back face (y = -le, z = k): only if k > 0
                if k > 0:
                    for i in range(-le, le + 1):
                        try_add_connection_3d(i, -le, k)
                
                # Right face (x = le, z = k)
                for j in range(-le, le + 1):
                    if k == 0 and j < 0:  # z=0 plane constraint
                        continue
                    try_add_connection_3d(le, j, k)
                
                # Left face (x = -le, z = k)
                for j in range(-le, le + 1):
                    if k == 0 and j < 0:  # z=0 plane constraint
                        continue
                    try_add_connection_3d(-le, j, k)
    
    return np.array(connections)

def create_ground_structure(
    elem: tuple, 
    dim:int=2, 
    level: int=3,
    tag_mapping=None,
) -> np.ndarray:
    """Create ground structure connections within a given region.
    
    Args:
        elem (tuple): Number of elements in each dimension.
        dim (int, optional): Dimension of the structure. Defaults to 2. 
        level (int, optional): Level of connections. Defaults to 3.
        tag_mapping (np.ndarray, optional): Mapping from grid indices to node tags. 
                                            If None, uses default sequential tagging. Defaults to None.
        
    Returns:
        np.ndarray: Array of shape (n, 2) containing pairs of connected node tags.
    """
    assert len(elem) == dim, "Element dimension mismatch."
    # map to tags if provided 
    if tag_mapping is None:
        tag_mapping = np.arange(np.prod(elem)).reshape(elem)
    assert tag_mapping.shape == elem, f"Tag mapping shape mismatch, expect {elem}, got {tag_mapping.shape}"
    
    conn_level = create_connection_level(level=level, dim=dim)
    connections = []
    
    for idx in np.ndindex(elem):
        for delta in conn_level:
            neighbor = tuple(np.array(idx) + delta)
            if all(0 <= neighbor[d] < elem[d] for d in range(dim)):
                connections.append((tag_mapping[idx], tag_mapping[neighbor])) 
    
    return np.array(connections)
    

# ============ Unchecked ===========================  

def create_unstructured_ground_structure(
    points: np.ndarray,
    cells: np.ndarray,
    level: int = 1,
    dim: int = 2,
    tag_mapping: Optional[np.ndarray] = None,
    max_distance: Optional[float] = None,
) -> np.ndarray:
    """
    Create ground structure connections for an unstructured mesh.
    
    Args:
        points: Array of shape (n_points, dim) containing point coordinates
        cells: Array of shape (n_cells, n_vertices_per_cell) containing cell connectivity
               For 2D: triangles (3 vertices) or quads (4 vertices)
               For 3D: tets (4 vertices) or hexes (8 vertices)
        level: Connection level (1 = within elements, 2 = to neighbors, etc.)
        dim: Dimension (2 or 3)
        tag_mapping: Optional mapping from point indices to tags. If None, uses indices.
        max_distance: Optional maximum distance for connections (useful for level > 1)
    
    Returns:
        np.ndarray: Array of shape (n_connections, 2) containing node tag pairs
    
    Example:
        # For a simple triangular mesh
        points = np.array([[0, 0], [1, 0], [0.5, 1], [1.5, 1]])
        cells = np.array([[0, 1, 2], [1, 3, 2]])  # Two triangles
        connections = create_unstructured_ground_structure(points, cells, level=2)
    """
    n_points = points.shape[0]
    
    # Use point indices as tags if not provided
    if tag_mapping is None:
        tag_mapping = np.arange(n_points)
    
    # Build element-to-element adjacency (neighbor map)
    elem_neighbors = _build_element_neighbors(cells)
    
    # Get all connections up to the specified level
    connections = set()
    
    for cell_idx in range(len(cells)):
        # Get cells within the connection level
        cells_in_range = _get_cells_within_level(cell_idx, elem_neighbors, level)
        
        # Get all points in these cells
        points_in_range = set()
        for c_idx in cells_in_range:
            points_in_range.update(cells[c_idx])
        
        # Create connections from current cell vertices to all points in range
        current_cell_points = cells[cell_idx]
        
        for pt_i in current_cell_points:
            for pt_j in points_in_range:
                if pt_i >= pt_j:  # Avoid duplicates and self-connections
                    continue
                
                # Optional distance filtering
                if max_distance is not None:
                    dist = np.linalg.norm(points[pt_i] - points[pt_j])
                    if dist > max_distance:
                        continue
                
                # Add connection using tags
                tag_i, tag_j = tag_mapping[pt_i], tag_mapping[pt_j]
                connections.add((min(tag_i, tag_j), max(tag_i, tag_j)))
    
    return np.array(sorted(connections))


def _build_element_neighbors(cells: np.ndarray) -> dict:
    """
    Build element-to-element adjacency through shared faces/edges.
    
    Args:
        cells: Array of shape (n_cells, n_vertices_per_cell)
    
    Returns:
        dict: Mapping from cell index to set of neighbor cell indices
    """
    n_cells = len(cells)
    neighbors = defaultdict(set)
    
    # Build face-to-cell mapping
    face_to_cells = defaultdict(list)
    
    for cell_idx, cell in enumerate(cells):
        # Get all faces (edges in 2D, triangular faces in 3D)
        faces = _get_cell_faces(cell)
        
        for face in faces:
            # Sort face vertices for consistent lookup
            face_key = tuple(sorted(face))
            face_to_cells[face_key].append(cell_idx)
    
    # Build neighbor relationships
    for face_key, cell_indices in face_to_cells.items():
        if len(cell_indices) == 2:  # Shared face
            c1, c2 = cell_indices
            neighbors[c1].add(c2)
            neighbors[c2].add(c1)
    
    return dict(neighbors)


def _get_cell_faces(cell: np.ndarray) -> List[np.ndarray]:
    """
    Get all faces of a cell.
    
    For 2D (triangles/quads): faces are edges
    For 3D (tets/hexes): faces are triangles/quads
    """
    n_vertices = len(cell)
    
    if n_vertices == 3:  # Triangle (2D)
        return [
            cell[[0, 1]],
            cell[[1, 2]],
            cell[[2, 0]],
        ]
    elif n_vertices == 4:  # Quad (2D) or Tet (3D)
        # Check if it's likely a tet (would need 3D point check, but approximate)
        # For now, assume quads in 2D, tets in 3D based on context
        # You may need to pass 'dim' to distinguish
        # Assuming quad for 2D:
        return [
            cell[[0, 1]],
            cell[[1, 2]],
            cell[[2, 3]],
            cell[[3, 0]],
        ]
    elif n_vertices == 8:  # Hexahedron (3D)
        # Hex faces (6 quad faces)
        return [
            cell[[0, 1, 2, 3]],  # Bottom
            cell[[4, 5, 6, 7]],  # Top
            cell[[0, 1, 5, 4]],  # Front
            cell[[2, 3, 7, 6]],  # Back
            cell[[0, 3, 7, 4]],  # Left
            cell[[1, 2, 6, 5]],  # Right
        ]
    else:
        raise ValueError(f"Unsupported cell type with {n_vertices} vertices")


def _get_cells_within_level(
    cell_idx: int,
    elem_neighbors: dict,
    level: int
) -> Set[int]:
    """
    Get all cells within a given connection level using BFS.
    
    Args:
        cell_idx: Starting cell index
        elem_neighbors: Element neighbor mapping
        level: Maximum level to traverse
    
    Returns:
        Set of cell indices within the level
    """
    if level < 1:
        return {cell_idx}
    
    visited = {cell_idx}
    current_level = {cell_idx}
    
    for lv in range(level):
        next_level = set()
        for c in current_level:
            if c in elem_neighbors:
                for neighbor in elem_neighbors[c]:
                    if neighbor not in visited:
                        next_level.add(neighbor)
                        visited.add(neighbor)
        current_level = next_level
        
        if not current_level:  # No more neighbors
            break
    
    return visited


def create_unstructured_ground_structure_with_distance(
    points: np.ndarray,
    cells: np.ndarray,
    max_distance: float,
    dim: int = 2,
    tag_mapping: Optional[np.ndarray] = None,
    min_distance: float = 0.0,
) -> np.ndarray:
    """
    Alternative approach: Create connections based purely on distance.
    
    This is simpler but may create many more connections.
    
    Args:
        points: Array of shape (n_points, dim)
        cells: Not used in this version, kept for API consistency
        max_distance: Maximum connection distance
        dim: Dimension
        tag_mapping: Optional tag mapping
        min_distance: Minimum connection distance (to exclude very short connections)
    
    Returns:
        Array of connections
    """
    n_points = points.shape[0]
    
    if tag_mapping is None:
        tag_mapping = np.arange(n_points)
    
    connections = set()
    
    for i in range(n_points):
        for j in range(i + 1, n_points):
            dist = np.linalg.norm(points[i] - points[j])
            
            if min_distance <= dist <= max_distance:
                tag_i, tag_j = tag_mapping[i], tag_mapping[j]
                connections.add((min(tag_i, tag_j), max(tag_i, tag_j)))
    
    return np.array(sorted(connections))


def visualize_unstructured_ground_structure_2d(
    points: np.ndarray,
    cells: np.ndarray,
    connections: np.ndarray,
    tag_mapping: Optional[np.ndarray] = None,
):
    """
    Visualize 2D unstructured ground structure.
    
    Args:
        points: Point coordinates (n, 2)
        cells: Cell connectivity
        connections: Connection pairs
        tag_mapping: Optional tag mapping
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    
    if tag_mapping is None:
        tag_mapping = np.arange(len(points))
    
    # Create reverse mapping: tag -> point index
    tag_to_idx = {tag: idx for idx, tag in enumerate(tag_mapping)}
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Draw cells (mesh)
    for cell in cells:
        cell_points = points[cell]
        poly = Polygon(cell_points, fill=False, edgecolor='lightgray', 
                      linewidth=1, linestyle='--')
        ax.add_patch(poly)
    
    # Draw connections
    for tag_i, tag_j in connections:
        if tag_i in tag_to_idx and tag_j in tag_to_idx:
            idx_i = tag_to_idx[tag_i]
            idx_j = tag_to_idx[tag_j]
            
            ax.plot([points[idx_i, 0], points[idx_j, 0]],
                   [points[idx_i, 1], points[idx_j, 1]],
                   'b-', alpha=0.3, linewidth=1)
    
    # Draw nodes
    ax.plot(points[:, 0], points[:, 1], 'ro', markersize=6)
    
    # Label nodes with tags
    for idx, tag in enumerate(tag_mapping):
        ax.text(points[idx, 0], points[idx, 1], str(tag),
               fontsize=8, ha='center', va='bottom')
    
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Unstructured Ground Structure')
    plt.tight_layout()
    plt.show() 
