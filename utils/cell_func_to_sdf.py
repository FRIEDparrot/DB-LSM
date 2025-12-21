import numpy as np 
from ..utils.domain import Domain

"""
Convert a TPMS cell function to an SDF representation. 
"""

def cell_func_to_sdf(cell_func, domain:Domain, resolution:int=64):
    """
    Convert a TPMS cell function to an SDF representation.

    Parameters:
    -----------
    cell_func: callable
        A function that takes in (x, y, z) coordinates and returns the cell function value.
    domain: Domain
        The spatial domain over which to evaluate the cell function.
    resolution: int
        The number of points along each axis to sample.

    Returns:
    --------
    sdf: np.ndarray
        A 3D numpy array representing the signed distance field.
    """
    # Create a grid of points in the specified domain
    X, Y, Z = domain.meshgrid(resolution)
    
    # Evaluate the cell function on the grid
    sdf = cell_func(X, Y, Z)

    return sdf