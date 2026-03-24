from dolfinx import fem
import ufl
from dolfinx.fem.petsc import LinearProblem
import os

from cellgen.mechanics import strain, stress_e
from cellgen.examples import initialize_cantilever_example
from cellgen.drivers import DensityLSMDriverConfig
from cellgen.problems import (
    DensityLSMOptimProblem,
    DensityLevelSetOptimProblemConfig
)

os.chdir(os.path.dirname(__file__))

# global parameters + region load definition
elx, ely = 100, 50    # elements in x and y direction

class MyBeamProblem(DensityLSMOptimProblem):
    def __init__(self):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example(
            L=1.0, H=0.5, elx=elx, ely=ely, hole_x=9, hole_y=5
        )
        config = DensityLevelSetOptimProblemConfig(
            vol_frac=0.4,
            max_iterations=50,
            penalty=3.0,
            density_reinit_interval=10,
            level_set_reinit_interval=2,
            heuristic_prop=0.4,
            backend_type="oc",
            rho_min=1e-3,
            rho_max=1.0 - 1e-3,
            apply_density_filter=True,
            apply_proj_filter=True,
            result_dir="density_lsm_optim_results/",
            result_filename="density_lsm_optim.xdmf",
        )
        V0 = fem.functionspace(msh, ("DG", 0))
        super().__init__(mat, msh, V0=V0, V1=V1, phi0=phi0, config=config)
        self.traction = fem.Constant(msh, (0.0, -1.5e6))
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

        problem = LinearProblem(a, L, petsc_options_prefix="fem", bcs=self.bcs)
        u_sol = problem.solve()
        return u_sol

def main():
    problem = MyBeamProblem()
    print("Begin Density-Based level set optimization")
    drv_config = DensityLSMDriverConfig(
        hole_nucleation=True,
        nucleation_depth=0.15,
    )
    problem.solve(driver_config=drv_config)

if __name__ == "__main__":
    main()
