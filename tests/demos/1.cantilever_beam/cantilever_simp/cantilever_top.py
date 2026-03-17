from dolfinx import fem
import numpy as np
import ufl
from cellgen.problems import initialize_cantilever_problem
from cellgen.top import SIMPOptimProblem, level_set_to_density
from cellgen.utils import min_mesh_size
from cellgen.mechanics import strain, stress_e

import os

from cellgen.utils.fast_linear_solver import solve_linear_problem

os.chdir(os.path.dirname(__file__))


class BeamProblem(SIMPOptimProblem):
    def __init__(self, vol_frac=0.4):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_problem(
            L=1.0, H=0.5, elx=100, ely=50, hole_x=1, hole_y=1,
        )
        V_rho = fem.functionspace(msh, ("DG", 0))

        self.simp_rho, _, _ = level_set_to_density(
            phi=phi0,
            V_rho=V_rho,
            vol_frac=vol_frac,
            rho_min=1e-3,
            rho_max=1.0,
            tol=1e-5,
        )
        self.simp_rho.x.array[:] = np.where(self.simp_rho.x.array > 0.4, 0.8, 1e-3)

        super().__init__(
            mat, msh, V0=V_rho,
            vol_frac=vol_frac, penalty=3.0,
            backend="oc",
        )
        # create the function space for displacement
        self.bcs = bcs
        self.V = V2
        self.ds_load = ds_load

    def initialize_density(self):
        rho = fem.Function(self.V0)
        rho.x.array[:] = self.simp_rho.x.array[:]
        rho.x.scatter_forward()
        return rho, None

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        # define load and boundary conditions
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
    problem = BeamProblem(vol_frac=0.4)
    # problem.solve(max_iteration=50, filename="simp_result.xdmf")
    result = problem.solve(
        max_iteration=200,
        filename="simp_result_poor_condition.xdmf",
    )
    print(result)

if __name__ == "__main__":
    beam_problem()
