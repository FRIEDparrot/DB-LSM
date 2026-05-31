from dolfinx import fem
import ufl
import numpy as np

from cellgen.mechanics import strain, stress_e
from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.utils import solve_linear_problem, LinearSolver

from cellgen.problems import (
    DensityLSMOptimProblem,
    DensityLSMProblemConfig
)

"""
broken structures can give 2x compliance
"""

class TestCantileverDBLSMProblem(DensityLSMOptimProblem):
    def __init__(self, config: DensityLSMProblemConfig, elx= 100, ely=50, hole_x=6, hole_y=4, cond="holes"):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example_mid(
            L=1.0, H=0.5, elx=elx, ely=ely, hole_x=hole_x, hole_y=hole_y, cond=cond
        )
        V0 = fem.functionspace(msh, ("DG", 0))

        node_coords = V1.tabulate_dof_coordinates().reshape(-1, 3) 
        def locate_mid(xx):
            return np.isclose(xx[0], 0.5, atol=0.02) & (xx[1] < 0.45)
        
        is_center = locate_mid(node_coords.T).T  # just to make sure we have the right dofs
        phi0.x.array[is_center] = -1  # set it to void 
        print("erase ", np.sum(is_center), " dofs")

        super().__init__(mat, msh, V0=V0, V1=V1, phi0=phi0, config=config)
        self.traction = fem.Constant(msh, (0.0, -1.5e6))
        self.V2 = V2
        self.bcs = bcs
        self.ds_load = ds_load

        self._mu = fem.Function(self.V0)
        self._lmbda = fem.Function(self.V0)
        u = ufl.TrialFunction(self.V2)  # displacement field
        v = ufl.TestFunction(self.V2)
        epsilon_v = strain(v)
        epsilon_u = strain(u)
        sigma_u = stress_e(mu=self._mu, lmbda=self._lmbda, epsilon=epsilon_u)

        # compute a and L (since we don't remove ds_load, we use it)
        a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        L = ufl.inner(self.traction, v) * self.ds_load  # rho * g * dx + f * v * ds
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)
        self.L_form = fem.form(L)
        self.u_sol = fem.Function(self.V2)

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._solver.solve(L_form=self.L_form, u=self.u_sol)
        return self.u_sol
    

def main():
    import os
    os.chdir(os.path.dirname(__file__))
    problem = TestCantileverDBLSMProblem(config=DensityLSMProblemConfig(
        vol_frac=0.4,
        max_iterations=25,
        use_HJ_steps=False,
        write_displacement=True,
    ))
    problem.solve()

if __name__ == "__main__":
    main()