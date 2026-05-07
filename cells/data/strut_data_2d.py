import numpy as np 

"""
define lattice structure in 2D [0, 1] x [0, 1] range 
"""

def get_square_strut_data_2d():
    points = np.array([
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
    ])
    grids = np.array([
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 1],
    ])
    return points, grids

def get_face_center_strut_data_2d():
    # Test 2D strut cell
    points = np.array([
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
    ])

    grids = np.array([
        [0, 1],  # Bottom edge
        [1, 2],  # Right edge
        [2, 3],  # Top edge
        [3, 0],  # Left edge
        [0, 2],  # Diagonal
        [1, 3],  # Diagonal 
    ])
    return points, grids

def get_cell_strut_data_2d(t=1 / 3):
    assert 0 < t < 0.5, "t should be in (0, 0.5)"
    mp = [t, 1-t]
    points = np.array([
        [mp[0], 0],
        [mp[1], 0],
        [1, mp[0]],
        [1, mp[1]],
        [mp[1], 1],
        [mp[0], 1],
        [0, mp[1]],
        [0, mp[0]],
        [mp[0], mp[0]],
        [mp[1], mp[0]],
        [mp[1], mp[1]],
        [mp[0], mp[1]],
    ])
    
    grids = np.array([
        [0, 8],
        [1, 9],
        [2, 9],
        [3, 10],
        [4, 10],
        [5, 11],
        [6, 11],
        [7, 8],
        [8, 9],
        [9, 10],
        [10, 11],
        [11, 8],
    ])
    
    return points, grids

def get_diamond_data_2d(t=2 / 3):
    # build 2-D cell geometry
    assert 0 < t < 1, "t should be in (0, 1)"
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

def get_rect_pivot_data_2d(t=0.25):
    assert 0 < t < 0.5, "t should be in (0, 0.5)"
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

def get_center_cross_data_2d():
    r"""
    Create a center-cross lattice within ``[0, 1] x [0, 1]``.
    """
    points = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.5, 0.0],
        [1.0, 0.5],
        [0.5, 1.0],
        [0.0, 0.5],
        [0.5, 0.5],
    ])
    grid = np.array([
        [0, 4], [4, 1],
        [1, 5], [5, 2],
        [2, 6], [6, 3],
        [3, 7], [7, 0],
        [4, 8], [5, 8], [6, 8], [7, 8],
    ])
    return points, grid

def get_inner_square_data_2d(t=0.25):
    r"""
    Create an inner-square lattice with connectors.
    """
    assert 0 < t < 0.5, "t should be in (0, 0.5)"
    points = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [t, t],
        [1 - t, t],
        [1 - t, 1 - t],
        [t, 1 - t],
    ])
    grid = np.array([
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ])
    return points, grid

def get_hexagon_star_data_2d(t=0.2):
    r"""
    Create a hexagon ring with center spokes.
    """
    assert 0 < t < 0.5, "t should be in (0, 0.5)"
    points = np.array([
        [0.5, 0.0],
        [1.0, t],
        [1.0, 1 - t],
        [0.5, 1.0],
        [0.0, 1 - t],
        [0.0, t],
        [0.5, 0.5],
    ])
    grid = np.array([
        [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0],
        [6, 0], [6, 2], [6, 4],
    ])
    return points, grid

def get_triangle_lattice_data_2d(t=0.5):
    r"""
    Create a triangular lattice with a middle row at ``y = t``.
    """
    assert 0 < t < 1, "t should be in (0, 1)"
    points = np.array([
        [0.0, 0.0],
        [0.5, 0.0],
        [1.0, 0.0],
        [0.25, t],
        [0.75, t],
        [0.0, 1.0],
        [0.5, 1.0],
        [1.0, 1.0],
    ])
    grid = np.array([
        [0, 1], [1, 2],
        [3, 4],
        [5, 6], [6, 7],
        [0, 3], [1, 3], [1, 4], [2, 4],
        [3, 5], [3, 6], [4, 6], [4, 7],
    ])
    return points, grid

def get_octagon_spoke_data_2d(t=0.2):
    r"""
    Create an octagon ring with center spokes.
    """
    assert 0 < t < 0.5, "t should be in (0, 0.5)"
    points = np.array([
        [t, 0.0],
        [1 - t, 0.0],
        [1.0, t],
        [1.0, 1 - t],
        [1 - t, 1.0],
        [t, 1.0],
        [0.0, 1 - t],
        [0.0, t],
        [0.5, 0.5],
    ])
    grid = np.array([
        [0, 1], [1, 2], [2, 3], [3, 4],
        [4, 5], [5, 6], [6, 7], [7, 0],
        [8, 0], [8, 2], [8, 4], [8, 6],
    ])
    return points, grid

def get_center_diamond_data_2d(t=0.2):
    r"""
    Create a centered diamond lattice with corner spokes.
    """
    assert 0 < t < 0.5, "t should be in (0, 0.5)"
    points = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.5, 0.5 - t],
        [0.5 + t, 0.5],
        [0.5, 0.5 + t],
        [0.5 - t, 0.5],
        [0.5, 0.5],
    ])
    grid = np.array([
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [4, 8], [5, 8], [6, 8], [7, 8],
        [0, 8], [1, 8], [2, 8], [3, 8],
    ])
    return points, grid

def get_triple_contact_web_data_2d(t=0.2):
    r"""
    Create a 2D web lattice with three contacts on each vertical boundary.
    """
    assert 0 < t < 0.5, "t should be in (0, 0.5)"
    points = np.array([
        [0.0, t],
        [0.0, 0.5],
        [0.0, 1.0 - t],
        [1.0, t],
        [1.0, 0.5],
        [1.0, 1.0 - t],
        [0.5, t],
        [0.5, 0.5],
        [0.5, 1.0 - t],
        [0.25, 0.5],
        [0.75, 0.5],
    ])
    grid = np.array([
        [0, 6], [1, 9], [2, 8],
        [3, 6], [4, 10], [5, 8],
        [6, 7], [7, 8],
        [9, 7], [7, 10],
        [6, 9], [10, 8],
    ])
    return points, grid

def get_quad_contact_ladder_data_2d(t=0.15):
    r"""
    Create a ladder lattice with four contacts on each vertical boundary.
    """
    assert 0 < t < 0.25, "t should be in (0, 0.25)"
    points = np.array([
        [0.0, t],
        [0.0, 0.5 - t],
        [0.0, 0.5 + t],
        [0.0, 1.0 - t],
        [1.0, t],
        [1.0, 0.5 - t],
        [1.0, 0.5 + t],
        [1.0, 1.0 - t],
        [0.5, t],
        [0.5, 0.5 - t],
        [0.5, 0.5],
        [0.5, 0.5 + t],
        [0.5, 1.0 - t],
    ])
    grid = np.array([
        [0, 8], [1, 9], [2, 11], [3, 12],
        [4, 8], [5, 9], [6, 11], [7, 12],
        [8, 9], [9, 10], [10, 11], [11, 12],
        [1, 10], [2, 10], [10, 5], [10, 6],
        [9, 11],
    ])
    return points, grid

if __name__ == "__main__":
    pts, conns = get_cell_strut_data_2d(t=0.2)
    print("Points:\n", pts)
    print("Connections:\n", conns)
