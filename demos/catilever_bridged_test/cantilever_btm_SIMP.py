from dolfinx import fem
import numpy as np
import ufl

from cellgen.benchmarks import initialize_cantilever_example_bottom
from cellgen.problems import SIMPOptimProblem
from cellgen.top import level_set_to_density
from cellgen.mechanics import strain, stress_e

from cellgen.problems.simp_problem import SIMPOptimProblemConfig
from cellgen.utils.fast_linear_solver import solve_linear_problem


class CantileverBtmSIMPProblem(SIMPOptimProblem):
    def __init__(self, config: SIMPOptimProblemConfig, elx=100, ely=50, hole_x=3, hole_y=2):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example_bottom(
            L=1.0, H=0.5, elx=elx, ely=ely, hole_x=hole_x, hole_y=hole_y,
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
        self.bcs = bcs
        self.V = V2
        self.ds_load = ds_load

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        # define load and boundary conditions
        traction = np.array([0.0, -1.0e6])  # downward force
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


def main():
    import os
    os.chdir(os.path.dirname(__file__))
    config = SIMPOptimProblemConfig(
        vol_frac=0.4,
        max_iterations=50,
        result_dir="cantilever_btm_simp_results",
        result_filename="cantilever_btm_simp_result.xdmf",
        history_filename="cantilever_btm_simp_history.csv",
    )
    problem = CantileverBtmSIMPProblem(config=config, elx=100, ely=50, hole_x=3, hole_y=2)
    print("Begin cantilever beam SIMP optimization")
    problem.solve()
    print("End cantilever beam SIMP optimization")


if __name__ == "__main__":
    main()
