from cellgen.cells import CellSectionType, TPMSCell, StrutCell
from cellgen.cells.data.strut_cell_data import get_octahedron_data
from cellgen.utils import Domain

points, grid, d = get_octahedron_data()

dom1 = Domain([0, 0, 0, 1, 1, 1])
dom2  = Domain([-1,-1, -1, 1, 1, 1])

cell1 = StrutCell(points, grid, dom1, CellSectionType.CIRCLE, d)
file_path, metadata = cell1.create(mesh_size=0.2, domain=dom2)
print("generated cell mesh path :", file_path)
