import os 
from cellgen.cells.data import get_star_cube_data
from cellgen.cells import StrutCell 
from cellgen.utils import Region 

os.chdir(os.path.dirname(__file__))

points, grid = get_star_cube_data()
define_region = Region([0,0,0], [1, 1, 1], dim=3)
target_region = Region([0,0,0], [1, 1, 1], dim=3)
cell1 = StrutCell(define_region, points, grid)
path, meta = cell1.create(
    target_region, diameters=0.2, mesh_size=0.05,  
    file_name="../models/star_cube.msh"
)
print(f"Star cube cell created: {path}")
