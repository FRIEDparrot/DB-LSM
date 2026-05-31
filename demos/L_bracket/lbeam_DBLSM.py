from dolfinx import fem
import ufl

from cellgen.benchmarks.L_bracket import initialize_L_bracket
from cellgen.problems import DensityLSMOptimProblem
from cellgen.mechanics import strain, stress_e
from cellgen.problems import DensityLSMProblemConfig
from cellgen.utils import LinearSolver

class LBEAMDensityLSMProblem(DensityLSMOptimProblem):
    def __init__(self,
                 config: DensityLSMProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_load, design_mask = initialize_L_bracket()
        V0 = fem.functionspace(msh, ("DG", 0))
        config.strict_boundary_mask = False
        super().__init__(
            mat=mat,
            msh=msh,
            V0=V0,
            V1=V1,
            phi0=phi0,
            config=config,
            design_mask=design_mask,
        )
        self.pressure = fem.Constant(msh, (0.0, -1e6))  # downward surface load
        self.V2 = V2
        self.bcs = bcs
        self.ds_load = ds_load
        self.initialize_solver()

    def initialize_solver(self):
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)

        self._mu = fem.Function(self.V0)
        self._lmbda = fem.Function(self.V0)
        eps_u = strain(u)
        sigma_u = stress_e(mu=self._mu, lmbda=self._lmbda, epsilon=eps_u)
        eps_v = strain(v)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(self.pressure, v) * self.ds_load
        self._u_sol = fem.Function(self.V2)
        self._solver = LinearSolver(comm=self.msh.comm, a=a, bcs=self.bcs)
        self._L_form = fem.form(L)

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._solver.solve(L_form=self._L_form, u=self._u_sol)
        return self._u_sol
