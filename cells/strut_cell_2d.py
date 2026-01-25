import gmsh 
import numpy as np 

from cellgen.cells.base_cell import check_valid_strut 
from cellgen.utils import Region 

class StrutCell2D:
    """
    Create 2D strut cell mesh 
    """
    def __init__(self, 
                 region:Region, 
                 points: np.ndarray, 
                 grid: np.ndarray):
        self.region = region
        self.points = points
        self.grid = grid
        self.dim = 2
        assert self.region.dim == 2, "Region dimension must be 2D"
        check_valid_strut(points, grid, self.dim)
        
    def create(self, region: Region):
        pass 
    