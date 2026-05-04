import os
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from cellgen.cells import StrutCell, CellSectionType
from cellgen.cells.data import get_diamond_data_2d
from cellgen.utils import Region

region = Region([0.0, 0.0], [1.0, 1.0], dim=2)
points, grid = get_diamond_data_2d(t=0.2)
cell = StrutCell(region=region, points=points, grid=grid)

dias = np.ones(grid.shape[0]) * 0.1
lsf, coords = cell.to_lsf(region=region, section=CellSectionType.CIRCLE, diameters=dias, resolution=(32, 32))
print(lsf)
print(coords)