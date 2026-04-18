from dolfinx import fem
import ufl
from dolfinx.fem.petsc import LinearProblem
import os

from cellgen.mechanics import strain, stress_e
from cellgen.benchmarks import initialize_cantilever_example

from cellgen.problems import (
    DensityLSMOptimProblem,
    DensityLevelSetOptimProblemConfig
)

os.chdir(os.path.dirname(__file__))

class CantileverDBLSMProblem(DensityLSMOptimProblem):
    def __init__(self, config: DensityLevelSetOptimProblemConfig, elx= 100, ely=50, hole_x=6, hole_y=4, cond="holes"):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example(
            L=1.0, H=0.5, elx=elx, ely=ely, hole_x=hole_x, hole_y=hole_y, cond=cond
        )

        V0 = fem.functionspace(msh, ("DG", 0))
        super().__init__(mat, msh, V0=V0, V1=V1, phi0=phi0, config=config)
        self.traction = fem.Constant(msh, (0.0, -1.5e6))
        self.V2 = V2
        self.bcs = bcs
        self.ds_load = ds_load

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        u = ufl.TrialFunction(self.V2)  # displacement field
        v = ufl.TestFunction(self.V2)
        epsilon_v = strain(v)
        epsilon_u = strain(u)
        sigma_u = stress_e(mu=mu, lmbda=lmbda, epsilon=epsilon_u)

        # compute a and L (since we don't remove ds_load, we use it)
        a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        L = ufl.inner(self.traction, v) * self.ds_load  # rho * g * dx + f * v * ds

        problem = LinearProblem(a, L, petsc_options_prefix="fem", bcs=self.bcs)
        u_sol = problem.solve()
        return u_sol


