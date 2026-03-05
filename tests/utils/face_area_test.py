from dolfinx import mesh, fem, io
from cellgen.utils import element_volumes 
from mpi4py import MPI

msh = mesh.create_rectangle(
    MPI.COMM_WORLD,
    [[0.0, 0.0], [1.0, 1.0]],
    (10, 10),
    cell_type=mesh.CellType.quadrilateral)

area = element_volumes(msh)
print(area)