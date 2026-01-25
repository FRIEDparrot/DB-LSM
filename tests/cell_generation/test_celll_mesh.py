from cellgen.cells.data import schwarz_p
from cellgen.cells import CellSectionType, TPMSCell, StrutCell
from cellgen.cells.data.strut_cell_data import get_octahedron_data
from cellgen.utils import Region
from cellgen.plot import ImplicitPlotter, plotter

points, grid, d = get_octahedron_data()

dom1 = Region([0, 0, 0, 1, 1, 1])
dom2  = Region([-1,-1, -1, 1, 1, 1])

cell1 = StrutCell(dom1, points, grid, CellSectionType.CIRCLE, d)
file_path, metadata = cell1.create(mesh_size=0.2, region=dom2)
print("generated cell mesh path :", file_path)


# F = schwarz_p

# cell = TPMSCell(F)
# cell.create()

# plotter = ImplicitPlotter(cell)
# plotter.plot()