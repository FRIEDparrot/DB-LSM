from __future__ import annotations

import os
import numpy as np
from dolfinx import fem
import ufl

from cellgen.benchmarks import initialize_square_problem_2d
from cellgen.mechanics import strain, stress_e
from cellgen.problems import DensityLSMOptimProblem, DensityLSMProblemConfig
from cellgen.utils import solve_linear_problem


class Square2DDBLSMProblem(DensityLSMOptimProblem):
    def __init__(self, config: DensityLSMProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_square_problem_2d(
            L=0.5,
            H=0.5,
            elx=100,
            ely=100,
        )
        V0 = fem.functionspace(msh, ("DG", 0))
        super().__init__(mat=mat, msh=msh, V0=V0, V1=V1, phi0=phi0, config=config)
        self.V = V2
        self.bcs = bcs
        self.ds_load = ds_load
        self.traction_left = fem.Constant(self.msh, np.array([-1.0e6, 0.0]))
        self.traction_top = fem.Constant(self.msh, np.array([0.0, 1.0e6]))

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        u = ufl.TrialFunction(self.V)
        v = ufl.TestFunction(self.V)
        epsilon_u = strain(u)
        epsilon_v = strain(v)
        sigma_u = stress_e(mu, lmbda, epsilon_u)
        a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        L = (
            ufl.inner(self.traction_left, v) * self.ds_load(1)
            + ufl.inner(self.traction_top, v) * self.ds_load(2)
        )
        u_sol = fem.Function(self.V)
        solve_linear_problem(a, L, u_sol, bcs=self.bcs)
        return u_sol


def run_case(backend_type: str) -> None:
    cfg = DensityLSMProblemConfig(
        vol_frac=0.5,
        max_iterations=50,
        backend_type=backend_type,
        result_dir=f"square_2d_dbslm_{backend_type.replace('-', '_')}_results",
        result_filename=f"square_2d_dbslm_{backend_type.replace('-', '_')}.xdmf",
        history_filename=f"square_2d_dbslm_{backend_type.replace('-', '_')}_history.csv",
        mma_auxiliary_penalty=1.0e8,
        mma_log_constraint=False,
    )
    problem = Square2DDBLSMProblem(cfg)
    problem.solve()


def main():
    os.chdir(os.path.dirname(__file__))
    for backend_type in ("oc", "mma-bridged"):
        run_case(backend_type)


if __name__ == "__main__":
    main()
