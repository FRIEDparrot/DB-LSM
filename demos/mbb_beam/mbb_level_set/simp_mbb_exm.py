from dolfinx import fem
import numpy as np
import ufl
from cellgen.benchmarks.mbb_beam import initialize_mbb_beam_example
from cellgen.problems import SIMPOptimProblem
from cellgen.top import level_set_to_density
from cellgen.mechanics import strain, stress_e

import os

from cellgen.problems.simp_problem import SIMPOptimProblemConfig
from cellgen.utils.fast_linear_solver import solve_linear_problem

os.chdir(os.path.dirname(__file__))

class MBBBeamProblem(SIMPOptimProblem):
    def __init__(self):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_mbb_beam_example(
            L=1.5, H=0.5, elx=150, ely=50, hole_x=6, hole_y=4,
        )
        V_rho = fem.functionspace(msh, ("DG", 0))
        config = SIMPOptimProblemConfig(
            vol_frac=0.4,
            max_iterations=75,
            result_filename="../mbb_simp/mbb_beam_result.xdmf",
        )

        super().__init__(
            mat, msh, V0=V_rho, config=config
        )
        # create the function space for displacement
        self.bcs = bcs
        self.V = V2
        self.ds_load = ds_load

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        traction = np.array([0.0, -1.5e6])  # downward force
        t = fem.Constant(self.msh, traction)

        u = ufl.TrialFunction(self.V)
        v = ufl.TestFunction(self.V)
        epsilon_u = strain(u)
        epsilon_v = strain(v)
        sigma_u = stress_e(mu, lmbda, epsilon_u)
        a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        L = ufl.inner(t, v) * self.ds_load

        u_sol = fem.Function(self.V)
        solve_linear_problem(a, L, u_sol, bcs=self.bcs)
        return u_sol

def beam_problem():
    problem = MBBBeamProblem()
    result = problem.solve()
    print(result)

if __name__ == "__main__":
    beam_problem()