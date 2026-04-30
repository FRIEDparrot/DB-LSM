from typing import Any

from mpi4py import MPI
from dolfinx import fem
import ufl

from cellgen import solve_linear_problem, LinearSolver
from cellgen.problems import SIMPOptimProblem, SIMPOptimProblemConfig
from cellgen.benchmarks import initialize_cantilever_3d
from cellgen.mechanics import strain, stress_e

class Cantilever3dSIMPProblem(SIMPOptimProblem):
    def __init__(self, config: SIMPOptimProblemConfig):
        mat, msh, V1, V2, _, bcs, ds_load = initialize_cantilever_3d()
        V0 = fem.functionspace(msh, ("DG", 0))  # design variable space
        super().__init__(mat=mat, msh=msh, V0=V0, config=config)
        self.ds_load = ds_load
        self.V2 = V2
        self.bcs = bcs

        # here, we pre-build the linear solver to speed up the solving process
        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)

        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)
        self._u_sol = fem.Function(self.V2)

        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        eps_u = strain(u)
        eps_v = strain(v)

        sigma_u = stress_e(self._mu, self._lmbda, eps_u)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.dot(fem.Constant(self.msh, (0., -1.5e7, 0.)), v) * self.ds_load
        self._L_form =  fem.form(L)
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)

    def compute_displacement(self, mu: Any, lmbda: Any) -> fem.Function:
        # Create linear solver for the state equation
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._mu.x.scatter_forward()
        self._lmbda.x.scatter_forward()

        self._solver.solve(self._L_form, self._u_sol)
        # self._solver.solve(self._L_form, self._u_sol)
        return self._u_sol

def main():
    import os
    os.chdir(os.path.dirname(__file__))
    cfg = SIMPOptimProblemConfig(
        vol_frac=0.4,
        penalty=3.5,
        max_iterations=100,
        result_dir="simp_tests"
    )
    print("making pre-computations, this may take a while...")
    problem = Cantilever3dSIMPProblem(cfg)
    print("starting optimization...")
    problem.solve()

if __name__ == "__main__":
    main()
