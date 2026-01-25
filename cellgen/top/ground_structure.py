import numpy as np 

"""
Ground structure method for optimize the connection for strut cell structure.
"""
def create_connection_level(
    level: int = 3, 
    delta_theta: float = 3.0,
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
    
    conn_level = create_connection_level(level=level, dim=dim)
    connections = []
    
    # map to tags if provided 
    if tag_mapping is None:
        tag_mapping = np.arange(np.prod(elem)).reshape(elem)
    
    for idx in np.ndindex(elem):
        for delta in conn_level:
            neighbor = tuple(np.array(idx) + delta)
            if all(0 <= neighbor[d] < elem[d] for d in range(dim)):
                connections.append((tag_mapping[idx], tag_mapping[neighbor])) 
    
    return np.array(connections)
    

