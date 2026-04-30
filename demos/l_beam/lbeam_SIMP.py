from dolfinx import fem
import ufl

from cellgen.benchmarks.L_bracket import initialize_L_bracket
from cellgen.mechanics import strain, stress_e
from cellgen.problems import SIMPOptimProblemConfig, SIMPOptimProblem
from cellgen.utils import solve_linear_problem

class LBEAMSIMPProblem(SIMPOptimProblem):
    def __init__(self,
                 config: SIMPOptimProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_load, design_mask = initialize_L_bracket()
        V_rho = fem.functionspace(msh, ("DG", 0))
        super().__init__(
            mat=mat, msh=msh, V0=V_rho, config=config, design_mask=design_mask,
        )
        self.pressure = fem.Constant(msh, (0.0, -1e6))  # downward surface load
        self.V2 = V2
        self.bcs = bcs
        self.ds_load = ds_load

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        eps_u = strain(u)
        sigma_u = stress_e(mu=mu, lmbda=lmbda, epsilon=eps_u)
        eps_v = strain(v)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(self.pressure, v) * self.ds_load

        u_sol = fem.Function(self.V2)
        solve_linear_problem(a, L, u_sol, bcs=self.bcs)
        return u_sol