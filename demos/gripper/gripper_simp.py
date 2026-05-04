import numpy as np
from dolfinx import fem, io
from dolfinx.fem.petsc import assemble_vector
import ufl
from typing_extensions import override

from cellgen.benchmarks.gripper_2d import initialize_gripper_2d
from cellgen.mechanics import strain, stress_e

from cellgen.problems.simp_problem import SIMPOptimProblem, SIMPOptimProblemConfig
from cellgen.utils import element_centroids
from cellgen.utils.fast_linear_solver import LinearSolver


K_IN = 1.0e7
K_OUT = 1.0e7
F_IN = 1.0e8


class GripperSIMPProblem(SIMPOptimProblem):
    def __init__(self, config: SIMPOptimProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_Fin, ds_Fout, design_mask = initialize_gripper_2d(hole_x=0, hole_y=0)
        V0 = fem.functionspace(msh, ("DG", 0))
        super().__init__(
            mat, msh, V0=V0, config=config, design_mask=design_mask,
        )
        # create the function space for displacement
        self.bcs = bcs
        self.V1 = V1
        self.V2 = V2
        self.ds_Fin = ds_Fin
        self.ds_Fout = ds_Fout
        self.initialize_solver()


    @override
    def initialize_density(self) -> fem.Function:
        centroid = element_centroids(self.msh)
        rho = fem.Function(self.V0)
        rho.x.array[:] = 0.4
        rho.x.array[~self.design_mask] = 0.0

        # 3) solid panel under void: 0.70 <= y <= 0.75, x > 1.5
        void = (centroid[:, 0] >= 1.5) & (centroid[:, 1] >= 0.75)
        rho.x.array[void] = 0.0
        return rho

    def initialize_solver(self):
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        k_in = fem.Constant(self.msh, K_IN)  # scale ~1e8
        k_out = fem.Constant(self.msh, K_OUT)  # same magnitude scale

        self._mu = fem.Function(self.V0)
        self._lmbda = fem.Function(self.V0)
        # --- Strain & stress ---
        epsilon_u = strain(u)
        epsilon_v = strain(v)
        sigma_u = stress_e(self._mu, self._lmbda, epsilon=epsilon_u)

        # prescribed displacement for traction boundary condition
        # --- Material stiffness ---
        a_bulk = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        a_kin = ufl.inner(k_in * u[0], v[0]) * self.ds_Fin
        a_kout = ufl.inner(k_out * u[1], v[1]) * self.ds_Fout
        # traction applied
        traction_in = fem.Constant(self.msh, (F_IN, 0.0))  # scale ~1e7
        L_in = ufl.inner(traction_in, v) * self.ds_Fin

        self._u_sol = fem.Function(self.V2)
        # =========================================================
        # Final forms
        # =========================================================
        a = a_bulk + a_kin + a_kout
        L = L_in
        self._solver = LinearSolver(comm=self.msh.comm, a=a, bcs=self.bcs)
        self._L_pri = fem.form(L)  # primal form of L
        self._lmbda_sol = fem.Function(self.V2)
        self._L_adj = fem.form(F_IN * v[1] * self.ds_Fout)  # scale adjoint RHS

    @override
    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        # --- Solve ---
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._solver.solve(u=self._u_sol, L_form=self._L_pri)
        return self._u_sol

    def compute_sensitivity_mech(self, rho: np.ndarray, u: fem.Function) \
            -> tuple[float, np.ndarray]:
        """
        Compute objective J = ∫ u_y ds_Fout and its sensitivity.

        dJ/dρ_e = -p*(1-ρ_min)*ρ^(p-1) * (1/vol_e) * ∫_e ε(λ):C0:ε(u) dx

        Note sign: we MINIMIZE -J, so derivative passed to optimizer is +dJ/dρ_e
        """
        cfg = self.config
        v = ufl.TestFunction(self.V0)
        # compute u_out
        J = fem.assemble_scalar(fem.form(u[1] * self.ds_Fout))
        self._solve_adjoint_problem()
        epsilon_lmbda = strain(self._lmbda_sol)
        epsilon_u = strain(u)   # epsilon(u_out)
        sigma_lam = stress_e(
            self.mat.mu,
            self.mat.lmbda,
            epsilon= epsilon_lmbda
        )
        mutual_form = fem.form(
            ufl.inner(sigma_lam, epsilon_u) * v * ufl.dx
        )
        mutual_vec = assemble_vector(mutual_form)
        mutual_vec.ghostUpdate()
        me = mutual_vec.array.copy()          # shape: (n_elements,)
        me_avg = me / self.elem_vols          # normalize by element volume

        # ── SIMP chain rule ──────────────────────────────────────────
        # dJ/dρ_e = -p*(1-ρ_min)*ρ^(p-1) * mutual_avg_e
        dJ_drho = - cfg.penalty * (1.0 - cfg.rho_min) * rho ** (cfg.penalty - 1.0) * me_avg
        return float(-J), -dJ_drho

    def _solve_adjoint_problem(self):
        r"""
        Solve the adjoint problem of the

        K \lambda = L_out = \int w_y ds
        :return:
        """
        # create4 the adjoint problem L
        self._solver.solve(u=self._lmbda_sol, L_form=self._L_adj)

    @override
    def optim_target(self, rho: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """
        Override the optimization target to modify the target of displacement
        :param rho:
        :return:
        """
        design_mask = self.design_mask
        rho_filtered = self.dist_filter.apply(rho, design_mask=design_mask) if (self.dist_filter is not None) else rho
        if self.proj_filter is not None:
            rho_proj, factor = self.proj_filter.apply(rho_filtered)
        else:
            rho_proj = rho_filtered
            factor = np.ones_like(rho)

        mu, lmbda = self._get_lame_params(rho_proj)
        self.compute_displacement(mu, lmbda)
        J, dJ_drho = self.compute_sensitivity_mech(
            rho_proj, self._u_sol
        )
        dJ_drho_filtered = (
            self.dist_filter.apply(dJ_drho, design_mask=self.design_mask)
            if self.dist_filter is not None
            else dJ_drho
        )
        dJ_drho_filtered[~design_mask] = 0.0  # zero sensitivity outside design region
        dJ_drho_real = dJ_drho_filtered * factor  # chain rule for projection
        return rho_filtered, J, dJ_drho_real
