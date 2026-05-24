from dolfinx import fem
import numpy as np
import ufl
from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.problems import SIMPOptimProblem
from cellgen.top import level_set_to_density
from cellgen.mechanics import strain, stress_e

from cellgen.problems.simp_problem import SIMPOptimProblemConfig
from cellgen.utils.fast_linear_solver import LinearSolver

class CantileverSIMPProblem(SIMPOptimProblem):
    def __init__(self, config: SIMPOptimProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example_mid(
            L=1.0, H=0.5, elx=100, ely=50, hole_x=6, hole_y=4,
        )
        V_rho = fem.functionspace(msh, ("DG", 0))

        self.simp_rho, _, _ = level_set_to_density(
            phi=phi0,
            V_rho=V_rho,
            vol_frac=0.4,
            rho_min=1e-3,
            rho_max=1.0,
            tol=1e-5,
        )
        self.simp_rho.x.array[:] = np.where(self.simp_rho.x.array > 0.4, 0.8, 1e-3)
        super().__init__(
            mat, msh, V0=V_rho, config=config
        )
        # create the function space for displacement
        self._mu = fem.Function(self.V0)
        self._lmbda = fem.Function(self.V0)
        u = ufl.TrialFunction(V2)  # displacement field
        v = ufl.TestFunction(V2)
        epsilon_v = strain(v)
        epsilon_u = strain(u)
        sigma_u = stress_e(mu=self._mu, lmbda=self._lmbda, epsilon=epsilon_u)

        traction = fem.Constant(msh, (0.0, -1.5e6))  # downward force
        # compute a and L (since we don't remove ds_load, we use it)
        a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        L = ufl.inner(traction, v) * ds_load  # rho * g * dx + f * v * ds
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)
        self.L_form = fem.form(L)
        self.u_sol = fem.Function(V2)

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._solver.solve(L_form=self.L_form, u=self.u_sol)
        return self.u_sol
