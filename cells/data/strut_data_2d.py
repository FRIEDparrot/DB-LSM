import numpy as np 

"""
define lattice structure in 2D [0, 1] x [0, 1] range 
"""

def get_face_center_strut_data():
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

def get_cell_strut_data(t=1/3):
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

if __name__ == "__main__":
    pts, conns = get_cell_strut_data(t=0.2)
    print("Points:\n", pts)
    print("Connections:\n", conns)