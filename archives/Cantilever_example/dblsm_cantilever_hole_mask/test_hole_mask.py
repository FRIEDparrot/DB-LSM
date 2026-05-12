import os

from colored.background import back
from dolfinx import fem
from dolfinx.mesh import compute_midpoints
import ufl
import numpy as np

from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.mechanics import strain, stress_e
from cellgen.drivers import DensityLSMDriverConfig
from cellgen.problems import DensityLSMProblemConfig
from cellgen.utils import solve_linear_problem, element_centroids
from demos.cantilever_beam.cantilever_DBLSM import DensityLSMOptimProblem

os.chdir(os.path.dirname(os.path.realpath(__file__)))

class DBLSMHoleProblem(DensityLSMOptimProblem):
    def __init__(self,config: DensityLSMProblemConfig,  hole_x=0.6, hole_y=0.25, hole_r=0.15):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example_mid(
            L=1.0, H=0.5, elx=100, ely=50, hole_x=0, hole_y=0, cond="holes"
        )
        # create a hole at x = 0.6 with radius 0.15
        V0 = fem.functionspace(msh, ("DG", 0))

        # 1. punch a hole in phi0 (CG1)
        coords = V1.tabulate_dof_coordinates()
        dist = np.sqrt((coords[:, 0] - hole_x) ** 2 + (coords[:, 1] - hole_y) ** 2)
        phi0.x.array[dist < hole_r] = -1
        phi0.x.scatter_forward()

        # 2. element mask: mark hole cells as False
        mids = element_centroids(msh)
        dist_e = np.sqrt((mids[:, 0] - hole_x) ** 2 + (mids[:, 1] - hole_y) ** 2)
        design_mask = dist_e >= hole_r
        super().__init__(mat, msh, V0=V0, V1=V1, phi0=phi0, config=config, design_mask=design_mask)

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
        u_sol = fem.Function(self.V2)
        solve_linear_problem(a, L, u_sol, bcs=self.bcs)
        return u_sol

def main():
    hole_loc = [(0.65, 0.25, 0.16)]
    for (x,y,r) in hole_loc:
        config = DensityLSMProblemConfig(
            vol_frac=0.4,
            use_HJ_steps=True,
            backend_type="oc",
            max_iterations=50,
            result_dir=f"cantilever_hole_{x}_{y}_{r}"
        )
        drv_config = DensityLSMDriverConfig(
            hole_nucleation=True,
        )
        problem = DBLSMHoleProblem(
            config=config,hole_x=x, hole_y=y, hole_r=r
        )
        problem.solve(driver_config=drv_config)


if __name__ == "__main__":
    main()