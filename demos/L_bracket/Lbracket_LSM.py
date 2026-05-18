from dolfinx import fem
import ufl

from cellgen import effective_stress_u
from cellgen.problems import LevelSetOptimProblem, LevelSetProblemConfig
from cellgen.benchmarks.L_bracket import initialize_L_bracket
from cellgen.mechanics import strain, stress_e
from cellgen.utils import LinearSolver, heaviside_smooth


class LBEAMLSMProblem(LevelSetOptimProblem):
    def __init__(self,
                 config: LevelSetProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_load, design_mask = initialize_L_bracket()
        V0 = fem.functionspace(msh, ("DG", 0))
        super().__init__(
            mat=mat, msh=msh, V1=V1, phi0=phi0, config=config, # design_mask=design_mask,
        )
        self.pressure = fem.Constant(msh, (0.0, -1e6))  # downward surface load
        self.V2 = V2
        self.bcs = bcs
        self.ds_load = ds_load

        # initialize solver
        u, v = ufl.TrialFunction(self.V2), ufl.TestFunction(self.V2)
        self.rho_eff = fem.Function(V1, name="rho_eff")  # used to set phi every time
        sigma_u = effective_stress_u(
            mu=self.mat.mu, lmbda=self.mat.lmbda, u=u, rho=self.rho_eff,
        )
        eps_v = strain(v)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(self.pressure, v) * self.ds_load
        self._u_sol = fem.Function(self.V2)
        self._solver = LinearSolver(comm=self.msh.comm, a=a, bcs=self.bcs)
        self._L_form = fem.form(L)

    def compute_displacement(self, phi: fem.Function) -> fem.Function:
        self.rho_eff = heaviside_smooth(phi, self.Delta)
        self._solver.solve(u=self._u_sol, L_form=self._L_form)
        return self._u_sol
