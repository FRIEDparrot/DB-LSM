# ===================== test part ======================

def main():
    from gmsh_fem_pkg.tests.cell_data import get_cube_data
    points, grid, diameter = get_cube_data()
    cell = StrutCell(points, grid, section=CellSectionType.CIRCLE, diameter=0.2)
    cell.create(add_vertex=True, vertex_diameter=0.25, mesh_size=None, filename="cube.msh")
    volume = get_cell_density("cube.msh")
    print("cell density : ", volume)

if __name__ == '__main__':
    main()
    
import dolfinx as dfx
import gmshio

# Below is partial code of E:/works/PythonFEMAnalysis/gmsh_fem_pkg/cell_mesh_generation.py:
def get_cell_density(filename) -> float:
    """
    read the .msh file and calculate the relative density
    :param filename:
    :return:
    """
    domain, _, _ = gmshio.read_from_msh(filename,comm=MPI.COMM_WORLD, gdim=3)
    # calculate the volume integral

    # calculate the volume
    vol = dfx.fem.assemble_scalar(dfx.fem.form(1.0 * ufl.dx(domain)))  # assemble the volume
    return vol / 1.0

