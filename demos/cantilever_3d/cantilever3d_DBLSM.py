from dolfinx import fem
import ufl

from cellgen.problems import DensityLSMOptimProblem, DensityLSMProblemConfig
from cellgen.benchmarks import initialize_cantilever_3d
from cellgen.mechanics import strain, stress_e
from cellgen.utils import solve_linear_problem

class Cantilever3dDBLSMProblem(DensityLSMOptimProblem):
    def __init__(self, config: DensityLSMProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_3d()
        V0 = fem.functionspace(msh, ("DG", 0))  # design variable space
        super().__init__(mat=mat, msh=msh, V0=V0, V1=V1, phi0=phi0, config=config)
        self.ds_load = ds_load
        self.V2 = V2
        self.bcs = bcs

    def compute_displacement(self, mu, lmbda) -> fem.Function:
        u = fem.Function(self.V2)
        eps = strain(u)
        sigma = stress_e(eps, mu, lmbda)
        a = ufl.inner(sigma, eps) * ufl.dx
        L = ufl.dot(fem.Constant(self.msh, (0., -1e6, 0.)), ufl.TestFunction(self.V2)) * self.ds_load
        solve_linear_problem(a == L, u, bcs=self.bcs)
        return u