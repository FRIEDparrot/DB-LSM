from dolfinx import fem
import ufl

from cellgen import solve_linear_problem
from cellgen.problems import LevelSetOptimProblem, LevelSetProblemConfig
from cellgen.benchmarks.L_bracket import initialize_L_bracket
from cellgen.mechanics import strain, effective_stress_u
from cellgen.utils import heaviside

class LBEAMLSMProblem(LevelSetOptimProblem):
    def __init__(self,
                 config: LevelSetProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_load, design_mask = initialize_L_bracket()
        config.strict_boundary_mask = False
        super().__init__(
            mat=mat, msh=msh, V1=V1, phi0=phi0, bcs=bcs, config=config,
        )
        self.V2 = V2
        self.bcs = bcs
        self.ds_load = ds_load
        # initialize solver
        # self.phi_input = fem.Function(V1, name="phi_input")  # used to set phi every time
        # self.rho_eff = heaviside(self.phi_input)

        self._u_sol = fem.Function(self.V2)
        # self._solver = LinearSolver(comm=self.msh.comm, a=a, bcs=self.bcs)
        # self._L_form = fem.form(L)

    def compute_displacement(self, phi: fem.Function) -> fem.Function:
        pressure = fem.Constant(self.msh, (0.0, -1e6))  # downward surface load
        u, v = ufl.TrialFunction(self.V2), ufl.TestFunction(self.V2)
        rho_eff = heaviside(phi)   # expression
        sigma_u = effective_stress_u(
            mu=self.mat.mu, lmbda=self.mat.lmbda, u=u, rho=rho_eff,
        )
        eps_v = strain(v)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(pressure, v) * self.ds_load

        # self.phi_input.x.array[:] = phi.x.array
        # self.phi_input.x.scatter_forward()
        solve_linear_problem(a, L, self._u_sol, bcs=self.bcs)
        return self._u_sol
