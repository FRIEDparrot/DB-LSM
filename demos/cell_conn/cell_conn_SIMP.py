from typing import Any

import os

from dolfinx import fem, mesh, io
from mpi4py import MPI
from cellgen.problems import SIMPOptimProblem, SIMPOptimProblemConfig


os.chdir(os.path.dirname(os.path.realpath(__file__)))

class CellConnSIMPProblem(SIMPOptimProblem):
    def __init__(self, config:SIMPOptimProblemConfig):
        mat, msh,
        super().__init__(config=config)


    def compute_displacement(self, mu: Any, lmbda: Any) -> fem.Function:
        pass

if __name__ == "__main__":
    with io.XDMFFile(MPI.COMM_WORLD, "build_geom_phi.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(phi)
        xdmf.write_function(rho)
