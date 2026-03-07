import numpy as np
from dolfinx import mesh, fem
from mpi4py import MPI


from cellgen.sdf import reinitialize_level_set
from cellgen.materials import MaterialProperty

def initialize_cantilever_problem(
    L = 0.7,
    H = 0.3,
    elx = 70,
    ely = 30,
    hole_x = 6,
    hole_y = 4
):
    # Create mesh
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [[0.0, 0.0], [L, H]],
        [elx, ely],
        cell_type=mesh.CellType.quadrilateral
    )
    # Define material properties (dummy for now)
    mat = MaterialProperty(name="steel", E=200e9, nu=0.3)
    V0 = fem.functionspace(msh, ("Lagrange", 1))

    # initialize the level-set function, set it as cos functions
    phi0 = fem.Function(V0)
    coords = msh.geometry.x   # get the coordinates of the mesh points
    x = coords[:, 0]
    y = coords[:, 1]
    phi0.x.array[:] = np.cos(hole_x * np.pi * x/L) * np.cos(hole_y * np.pi * y/H)
    phi0.x.scatter_forward()
    phi0 = reinitialize_level_set(phi0)
    return mat, msh, V0, phi0

def compute_fem():
    r"""

    :return:
    """
    pass

def main():
    mat, msh, V0, phi0 = initialize_cantilever_problem()

if __name__ == "__main__":
    main()