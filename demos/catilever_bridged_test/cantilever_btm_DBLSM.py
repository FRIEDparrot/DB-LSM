from dolfinx import fem
import ufl

from cellgen.mechanics import strain, stress_e
from cellgen.benchmarks import initialize_cantilever_example_bottom
from cellgen.utils import solve_linear_problem
from cellgen.problems import (
    DensityLSMOptimProblem,
    DensityLSMProblemConfig
)


class CantileverBtmDBLSMProblem(DensityLSMOptimProblem):
    def __init__(self, config: DensityLSMProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example_bottom(
            L=1.0, H=0.5,
        )
        V0 = fem.functionspace(msh, ("DG", 0))
        super().__init__(mat, msh, V0=V0, V1=V1, phi0=phi0, config=config)
        self.traction = fem.Constant(msh, (0.0, -1.0e6))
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
        u_sol = fem.Function(self.V2)
        solve_linear_problem(a, L, u_sol, bcs=self.bcs)
        return u_sol

def main():
    import os 
    os.chdir(os.path.dirname(__file__))
    config = DensityLSMProblemConfig(
        vol_frac=0.3,
        max_iterations=100,
        use_HJ_steps=False,
        backend_type="mma-bridged",
        penalty=3.5,
        density_reinit_interval=10,
        beta_init=8,
        beta_second=100,
        beta_max=100,
        result_dir=f"cantilever_btm_mma_bridged_iter_50",
        density_filter_radius=1.5,
        norm_factor=3.0,
    )
    problem = CantileverBtmDBLSMProblem(config=config)
    print("Begin cantilever beam optimization")

    problem.solve()
    print("End cantilever beam optimization")

if __name__ == "__main__":
    main()
