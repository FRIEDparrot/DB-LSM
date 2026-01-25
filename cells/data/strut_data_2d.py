import numpy as np 

"""
define lattice structure in 2D [0, 1] x [0, 1] range 
"""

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