from __future__ import annotations

import os
import numpy as np
from mpi4py import MPI
from dolfinx import fem
from dolfinx.fem.petsc import assemble_vector
import ufl
from typing_extensions import override

from cellgen.benchmarks.gripper_2d import initialize_gripper_2d
from cellgen.mechanics import strain, stress_e, effective_lame_params
from cellgen.problems import DensityLSMOptimProblem, DensityLSMProblemConfig
from cellgen.drivers import DensityLSMOptimTargetResult
from cellgen.utils.fast_linear_solver import LinearSolver


K_IN = 1.0e7
K_OUT = 1.0e7
F_IN = 1.0e8


class GripperDBLSMProblem(DensityLSMOptimProblem):
    """Density-bridged level-set gripper problem."""

    def __init__(self, config: DensityLSMProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_Fin, dS_Fout, design_mask = initialize_gripper_2d()
        V0 = fem.functionspace(msh, ("DG", 0))
        super().__init__(
            mat=mat,
            msh=msh,
            V0=V0,
            V1=V1,
            phi0=phi0,
            config=config,
            design_mask=design_mask,
        )

        self.V2 = V2
        self.bcs = bcs
        self.ds_Fin = ds_Fin
        self.dS_Fout = dS_Fout

        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        k_in = fem.Constant(self.msh, K_IN)
        k_out = fem.Constant(self.msh, K_OUT)

        self._mu = fem.Function(self.V0)
        self._lmbda = fem.Function(self.V0)

        eps_u = strain(u)
        eps_v = strain(v)
        sigma_u = stress_e(self._mu, self._lmbda, epsilon=eps_u)

        a_bulk = ufl.inner(sigma_u, eps_v) * ufl.dx
        a_kin = ufl.inner(k_in * u[0], v[0]) * self.ds_Fin
        a_kout = ufl.inner(k_out * ufl.avg(u)[1], ufl.avg(v)[1]) * self.dS_Fout

        traction_in = fem.Constant(self.msh, (F_IN, 0.0))
        L_in = ufl.inner(traction_in, v) * self.ds_Fin

        self._u_sol = fem.Function(self.V2)
        self._solver = LinearSolver(
            comm=self.msh.comm,
            a=(a_bulk + a_kin + a_kout),
            bcs=self.bcs,
        )
        self._L_pri_form = fem.form(L_in)

        traction_out = fem.Constant(self.msh, (0.0, 1.0))
        L_adj = ufl.inner(traction_out, ufl.avg(v)) * self.dS_Fout
        self._L_adj_form = fem.form(L_adj)
        self._lmbda_sol = fem.Function(self.V2)

    @override
    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._solver.solve(u=self._u_sol, L_form=self._L_pri_form)
        return self._u_sol

    def _solve_adjoint_problem(self) -> None:
        self._solver.solve(u=self._lmbda_sol, L_form=self._L_adj_form)

    @override
    def optim_target(self, rho: np.ndarray, return_sens: bool = True) -> DensityLSMOptimTargetResult:
        cfg = self.config
        rho_filtered, rho_proj, drho_p_drho_f = self.filter_density(rho)
        mu, lmbda = effective_lame_params(
            E=self.mat.E,
            nu=self.mat.nu,
            rho=rho_proj,
            penalty=self.penalty,
            rho_min=cfg.rho_min,
            rho_max=cfg.rho_max,
        )
        mu_func = fem.Function(self.V0)
        mu_func.x.array[:] = mu
        lmbda_func = fem.Function(self.V0)
        lmbda_func.x.array[:] = lmbda
        u = self.compute_displacement(mu_func, lmbda_func)
        self._solve_adjoint_problem()

        J_local = fem.assemble_scalar(fem.form(-u[1] * self.dS_Fout))
        J = self.msh.comm.allreduce(J_local, op=MPI.SUM)

        v0 = ufl.TestFunction(self.V0)
        eps_u = strain(u)
        eps_lmbda = strain(self._lmbda_sol)
        sigma_u0 = stress_e(self.mat.mu, self.mat.lmbda, epsilon=eps_u)
        mutual_cell = assemble_vector(
            fem.form(ufl.inner(sigma_u0, eps_lmbda) * v0 * ufl.dx)
        )
        mutual_cell.ghostUpdate()
        mutual_avg = mutual_cell.array / self.elem_vols

        dJ_drho_raw = -cfg.penalty * (1.0 - cfg.rho_min) * rho_proj ** (cfg.penalty - 1.0) * mutual_avg
        dJ_drho_pre = (-dJ_drho_raw) * drho_p_drho_f
        dJ_drho_filtered = (
            self.density_filter.apply(dJ_drho_pre, design_mask=self.elem_mask)
            if self.density_filter is not None
            else dJ_drho_pre
        )
        dJ_drho_filtered[~self.elem_mask] = 0.0
        if not return_sens:
            beta = np.zeros_like(rho)
        else:
            sigma_u = stress_e(mu_func, lmbda_func, epsilon=eps_u)
            beta_cell = assemble_vector(
                fem.form(ufl.inner(sigma_u, eps_lmbda) * v0 * ufl.dx)
            )
            beta_cell.ghostUpdate()
            beta = beta_cell.array / self.elem_vols
            beta[~self.elem_mask] = 0.0

        return DensityLSMOptimTargetResult(
            rho_filtered=rho_filtered,
            J=J,
            dJ_drho=dJ_drho_filtered,
            beta=beta,
        )


def main() -> None:
    os.chdir(os.path.dirname(__file__))
    cfg = DensityLSMProblemConfig(
        vol_frac=0.25,
        max_iterations=150,
        backend_type="mma",
        use_HJ_steps=False,
        result_dir="gripper_dbslm_mma_results",
        result_filename="gripper_dbslm_mma.xdmf",
        history_filename="gripper_dbslm_mma_history.csv",
        mma_auxiliary_penalty=1.0e8,
        penalty=3.5,
        norm_factor=3.0,
        mma_log_constraint=False,
        apply_proj_filter=False,
        apply_allen_chain_filter=False,
    )
    problem = GripperDBLSMProblem(cfg)
    problem.solve()


if __name__ == "__main__":
    main()
