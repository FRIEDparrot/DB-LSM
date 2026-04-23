import numpy as np
from dolfinx import mesh, fem
from mpi4py import MPI
from transformers.models import phi

from cellgen import reinitialize_level_set
from cellgen.materials import StructuralSteel

def initialize_L_bracket():
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        n = [100, 100],
        cell_type=mesh.CellType.quadrilateral,
    )
    mat = StructuralSteel
    V1 = fem.functionspace(msh, ("P", 1))
    V2 = fem.functionspace(msh, ("P", 1, (msh.geometry.dim,)))

    phi0 = fem.Function(V1)
    phi0.x.array[:] = 1
    coords = msh.geometry.x
    for i in range(5):
        for j in range(5):
            cx = 0.1 + i * 0.2
            cy = 0.1 + j * 0.2
            radius = 0.05

            dist = np.sqrt((coords[:, 0] - cx) ** 2 + (coords[:, 1] - cy) ** 2)
            phi0.x.array[dist < radius] = -1

    phi0 = reinitialize_level_set(phi0)

    def fixed_end(xx):
        return np.logical_and(0 <=  xx[0] <= 0.4 , np.isclose(xx[1], 0.0, atol=1e-5))

    fixed_dofs = mesh.locate_entities_boundary(msh, 1, fixed_end)
    bc = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_dofs, V2)
    bcs = [bc]

    load_boundary = ufl.Measure(
        "ds", domain
    )

    return mat, msh, V1, V2, phi0, bcs, ds_load