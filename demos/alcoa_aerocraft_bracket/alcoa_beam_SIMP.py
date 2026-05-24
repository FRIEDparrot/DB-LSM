from typing import Any
from dolfinx import fem
import ufl

from cellgen import LinearSolver
from cellgen.problems import SIMPOptimProblem, SIMPOptimProblemConfig
from cellgen.benchmarks import initialize_alcoa_bracket_3d
from cellgen.mechanics import strain, stress_e

class AlcoaBracketSIMPProblem(SIMPOptimProblem):
    def __init__(self, config: SIMPOptimProblemConfig, **kwargs):
        mat, msh, V0, V1, V2, phi0, bcs, body_force, dx_load, design_mask = initialize_alcoa_bracket_3d(**kwargs)
        V0 = fem.functionspace(msh, ("DG", 0))  # design variable space
        self.V2 = V2 # displacement space 
        super().__init__(mat=mat, msh=msh, V0=V0, config=config, design_mask=design_mask)

        # initializethe linear solver
        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)
        self._u_sol = fem.Function(self.V2)

        u, v = ufl.TrialFunction(self.V2), ufl.TestFunction(self.V2)
        eps_u = strain(u)
        eps_v = strain(v)
        sigma_u = stress_e(self._mu, self._lmbda, eps_u)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.dot(body_force, v) * dx_load
        self._L_form = fem.form(L)
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)
        self._u_sol = fem.Function(self.V2) 

    def compute_displacement(self, mu: Any, lmbda: Any) -> fem.Function:
        # Create linear solver for the state equation
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._mu.x.scatter_forward()
        self._lmbda.x.scatter_forward()

        self._solver.solve(L_form=self._L_form, u=self._u_sol)
        return self._u_sol
