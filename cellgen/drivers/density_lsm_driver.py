"""Driver that orchestrates density/level-set switching with heuristic scheduler."""

from __future__ import annotations

from dataclasses import dataclass
import warnings
import time

import numpy as np
from dolfinx import fem
from typing import NamedTuple

from cellgen.problems.DensityLSMProblemProtocol import DensityLSMProblemProtocol
from cellgen.metrics import oia
from cellgen.backend.optim_backends import ObjectiveResult
from cellgen.schedulers.density_lsm_scheduler import (
    DensityLSMScheduler,
    DensityLSMSchedulerConfig,
    SchedulerDecision,
    SchedulerStage,
    UpdateStepType,
)
from cellgen.sdf import normalize_levelset
from cellgen.top import rho_from_phi
from cellgen.utils import solve_l2_projection, min_mesh_size

"""
Problems controls Drivers

Drivers provide interface only 
"""
class NucleationResult(NamedTuple):
    delta_nuc: np.ndarray   # the delta_phi after nucleation, in DG0 space, adding to the delta_phi
    n_nucleated: int        # number of cells where hole was punched
    ref_sensitivity: float  # the interface reference value used (for logging)
    threshold: float        # actual threshold applied

class _ObjectiveCallingParams(NamedTuple):
    rho_filtered: np.ndarray
    drho_dphi: np.ndarray
    J: float
    dJ_drho: np.ndarray
    shape_sens: np.ndarray
    meta: dict


@dataclass(frozen=True)
class DensityLSMDriverConfig:
    normalize_factor: float = 5.0 # factor x min_mesh_size to normalize the levelset
    # tolerance for compute oia between two methods for switching
    oia_switch_tolerance: float = -0.02  # oia threshold to switch to the better method
    compare_min_interval: int = 5  # minimum number of iterations between comparisons (to avoid noise)
    hole_nucleation: bool = False  # whether to allow manually hole nucleation in OC density mode
    # r in the criterion: nucleate when dJ/drho_i < r * min_j(B_j * dJ/drho_j)
    nucleation_factor: float = 1.2
    # interface band: cells where B*drho_dphi > band_fraction * peak(B*drho_dphi)
    nucleation_band_fraction: float = 0.10
    # saturation guard: only consider cells where drho_dphi < sat_fraction * peak(drho_dphi)
    # as candidates for nucleation (i.e. cells that are genuinely deep solid)
    nucleation_sat_fraction: float = 0.05
    # solid phi threshold: only nucleate in cells that are currently solid
    nucleation_phi_threshold: float = 0.15
    # how far below zero to push phi at nucleation sites (DG0, before L2 projection)
    nucleation_depth: float = 0.15
    # only attempt nucleation at reinitialization steps to avoid reacting to transient spikes
    nucleation_on_reinit_only: bool = True
    # minimum fraction of total cells that must be flagged before nucleation fires
    # (guards against single-cell noise triggers)
    nucleation_min_cell_fraction: float = 5e-4
    # whether filter level-set after density update
    filter_levelset_in_density: bool = False

class DensityLSMDriver:
    """Three-stage driver coordinating density bridge and velocity updates."""

    def __init__(
            self,
            *,
            problem: DensityLSMProblemProtocol,
            phi_init: fem.Function,
            config: DensityLSMDriverConfig | None = None,
    ) -> None:
        self.problem = problem
        self.config = config or DensityLSMDriverConfig()
        self.scheduler: DensityLSMScheduler = problem.scheduler
        self.scheduler_cfg: DensityLSMSchedulerConfig = self.scheduler.config

        # ================= We store both rho and phi and update simultaneously ===========================
        self.phi: fem.Function = phi_init
        self.h_min: float = min_mesh_size(self.problem.msh)
        # the actual update type used in the backend may differ in switching
        self.active_update_type = UpdateStepType.DENSITY  # using density | lsm based update
        self.compare_current_step = False
        self._last_compare_iteration = -self.config.compare_min_interval
        self.reinitialize_current_step = False

        # flag for permanently switch to lsm in stage 3 once plateau is detected or forced switch
        self.lsm_committed: bool = False
        self._last_plateau_iteration = {
            UpdateStepType.DENSITY: -self.scheduler_cfg.min_plateau_interval,
            UpdateStepType.LEVEL_SET: -self.scheduler_cfg.min_plateau_interval,
        }
        self._have_cached_fem = False  # a flag to set if there is cached result for calling
        self._cached_fem_result:_ObjectiveCallingParams|None = None  # tuple result
        self._last_epoch_time = time.time()
        # pre-compute the switching epoch threshold
        self.lsm_force_switch_threshold = int(
            self.scheduler_cfg.force_switch_threshold * self.scheduler_cfg.max_iterations,
        )

    # ------------------- scheduler decision handlers ------------------------------
    def _handle_scheduler_decision(self, decision: SchedulerDecision) -> None:
        """
        Function to handle the scheduler decision
        :param decision: signal from the scheduler to indicate whether to reinitialize or compare at next step
        :return:
        """
        epoch_num = self.scheduler.iteration
        plateau_signal = False
        if decision.plateau and self.scheduler.stage != SchedulerStage.DENSITY:
            plateau_signal = self._can_take_plateau_action(self.active_update_type)
            if plateau_signal:
                self._last_plateau_iteration[self.active_update_type] = epoch_num

        if self.scheduler.stage == SchedulerStage.DENSITY:
            # no comparison needed in stage 1, always use density updates
            self.active_update_type = UpdateStepType.DENSITY
            self.compare_current_step = False
        elif self.scheduler.stage == SchedulerStage.HEURISTIC:
            # switch when reinitialize or reach a plateau
            if epoch_num - self._last_compare_iteration >= self.config.compare_min_interval:
                self.compare_current_step = plateau_signal or decision.should_compare
                if self.compare_current_step:
                    self._last_compare_iteration = epoch_num
            else:
                self.compare_current_step = False
        else:
            # for self.scheduler.stage == SchedulerStage.LEVEL_SET
            # switch by plateau / force switch or compare
            exceed_switch_epoch = epoch_num >= self.lsm_force_switch_threshold
            switch = plateau_signal or exceed_switch_epoch
            if self.active_update_type == UpdateStepType.LEVEL_SET:
                self.compare_current_step = False
                self.lsm_committed = True
            elif switch:
                # switch the updating method permanently to lsm
                self.active_update_type = UpdateStepType.LEVEL_SET
                self.compare_current_step = False
                self.lsm_committed = True
                if not plateau_signal and exceed_switch_epoch:
                    warnings.warn(
                        f"Stage 3 forced LSM switch at iter {self.scheduler.iteration} "
                        f"({self.scheduler.iteration / self.scheduler.config.max_iterations:.0%} of budget) "
                        "without detecting a plateau. Result quality may be degraded."
                    )
            else:
                # compare without iteration limit in stage 3 since we want to switch as quick as possible
                self.compare_current_step = decision.should_compare
        self.reinitialize_current_step = (
                decision.should_reinitialize or self.compare_current_step
        )

    def _can_take_plateau_action(self, step_type: UpdateStepType) -> bool:
        last_iter = self._last_plateau_iteration[step_type]
        return (self.scheduler.iteration - last_iter) >= self.scheduler_cfg.min_plateau_interval

    def run(self) -> None:
        """Execute the staged optimization loop.

        - **Loop** : One loop contains multiple epochs, and loop will run until reinitialize flag set to true

        - **Epoch** : One epoch is one optimization step, the epoch structure is different for the
            2 types of density-based update. e.g. the forward cast frequency would be different
        """
        max_iters = self.scheduler.config.max_iterations
        prev_stage: SchedulerStage | None = None
        while self.scheduler.iteration < max_iters:
            stage = self.scheduler.stage
            if stage != prev_stage and  stage == SchedulerStage.HEURISTIC:
                # trigger comparison right after entering heuristic stage to determine the better method
                self.compare_current_step = True
                self._last_compare_iteration = self.scheduler.iteration
            self.phi, J = self.update()  # J is the objective value before updating
            elapsed = time.time() - self._last_epoch_time
            self._last_epoch_time = time.time()
            decision = self.scheduler.step(self.active_update_type, J)
            self.problem.log_epoch(
                method=self.active_update_type,
                phi_fn=self.phi,
                objective_val=J,
                elapsed=elapsed,
            )
            self._handle_scheduler_decision(decision)
            prev_stage = stage

    def update(self) -> tuple[fem.Function, float]:
        """
        Update current level-set function phi by selected method
        :return:
            J: float, value of objective
            phi_new: Function,
        """
        # compute fem to compute current objective and derivative
        phi = normalize_levelset(
            self.phi,
            h_min=self.h_min,
            factor=self.config.normalize_factor) if self.reinitialize_current_step else self.phi

        if self._have_cached_fem:
            rho_filtered, drho_dphi_arr, J, dJ_drho, shape_sens, meta = self._cached_fem_result
            self._have_cached_fem = False
        else:
            rho, drho_dphi, meta = self.problem.forward_cast(phi)
            drho_dphi_arr = drho_dphi.x.array
            rho_filtered, J, dJ_drho, shape_sens = self.problem.optim_target(rho.x.array)
        
        obj = _ObjectiveCallingParams(
            rho_filtered, drho_dphi_arr, J, dJ_drho, shape_sens, meta
        )
        phi_act = self._update_with_select(
           self.active_update_type, phi, obj,
        )
        # recompute J after update
        # if True:
        #     rho_new_cg1 = rho_from_phi(phi_act.x.array,alpha=meta["alpha"], beta=meta["beta"], V_f=0.4)
        #     rho_new = fem.Function(self.problem.V1)
        #     rho_new.x.array[:] = rho_new_cg1
        #     rho_new.x.scatter_forward()
        #     rho_new_dg0 = fem.Function(self.problem.V0)
        #     rho_new_dg0.interpolate(rho_new)
        #     _, J_act, dJ_drho_act, shape_sens_act = self.problem.optim_target(rho_new_dg0.x.array)
        #     print("after update :", J_act)

        if self.compare_current_step:
            # update the method of next step (also store cache)
            return self._update_compare(phi, phi_act, obj)
        return phi_act, J

    def _update_with_select(
            self,
            update_type: UpdateStepType,
            phi: fem.Function,
            obj: _ObjectiveCallingParams,
    ) -> fem.Function:
        """Take the necessary result and update type, return new level set function

        :param update_type:
        :param obj: the parameters needed for calling the update function
        :param meta: the meta info from forward cast, which may be used for some backend update
        :return:    phi_new
        """
        if  update_type == UpdateStepType.DENSITY:
            return self._update_density(
                phi, rho_filtered=obj.rho_filtered, drho_dphi=obj.drho_dphi, J=obj.J,
                dJ_drho=obj.dJ_drho, meta=obj.meta
            )
        elif update_type == UpdateStepType.LEVEL_SET:
            return self._update_levelset(phi, obj.J, obj.shape_sens)
        else:
            raise ValueError(f"Update method {update_type} is not supported")

    # --------------------------- comparisons and switching ---------------------------
    def _update_compare(
            self,
            phi: fem.Function,
            phi_act: fem.Function,
            obj: _ObjectiveCallingParams,
        ) -> tuple[fem.Function, float] :
        """
        Compare the OIA and dynamically switch the updating method
        .. note::
            since when we take a reinitialization step, it's almost sure that
                :math:`J_{i} > J_{i-1}` due to the spike after reinitialization.

        :param phi: level-set function before update, used for computing another trial step and OIA
        :param obj: objective, used for computing another trial step and OIA
        :param phi_act: level-set function updated
        :return:
    		rho_new if new type of step is accepted
        """
        # 1. take a ghost step of current active method
        rho_a, drho_dphi_a, meta_a = self.problem.forward_cast(phi_act)
        res_a = self.problem.optim_target(rho_a.x.array)
        deltaJ_a = res_a.J - obj.J   # increase of J after taking a step of active method

        # ========== 1. switch to inactive method if OIA is good enough ================
        inactive_update_type = UpdateStepType.DENSITY if (
                self.active_update_type is UpdateStepType.LEVEL_SET
        ) else UpdateStepType.LEVEL_SET
        phi_ina = self._update_with_select(
            update_type=inactive_update_type, phi=phi, obj=obj,
        )
        # 2. Evaluate FEM for trial step
        rho_i, drho_dphi_i, meta_i = self.problem.forward_cast(phi_ina)
        res_i = self.problem.optim_target(
            rho=rho_i.x.array
        )
        deltaJ_i = res_i.J - obj.J

        # 3. Compare the OIA & Switch the logic
        switch = oia(deltaJ_i, deltaJ_a) <= self.config.oia_switch_tolerance
        self._have_cached_fem = True
        if switch:
            # Update the history
            self._cached_fem_result = _ObjectiveCallingParams(
                rho_filtered=res_i.rho_filtered,
                drho_dphi=drho_dphi_i.x.array,
                J=res_i.J,
                dJ_drho=res_i.dJ_drho,
                shape_sens=res_i.beta,
                meta=meta_i,
            )
            self.active_update_type = inactive_update_type  # switch the method for next step
            return phi_ina, obj.J
        else:
            self._cached_fem_result = _ObjectiveCallingParams(
                rho_filtered=res_a.rho_filtered,
                drho_dphi=drho_dphi_a.x.array,
                J=res_a.J,
                dJ_drho=res_a.dJ_drho,
                shape_sens=res_a.beta,
                meta=meta_a,
            )
            return phi_act, obj.J

    def _update_density(self,
                        phi: fem.Function,
                        rho_filtered: np.ndarray,
                        drho_dphi: np.ndarray, J: float,
                        dJ_drho: np.ndarray,
                        meta: dict,
        ) \
            -> fem.Function:
        r"""
        Update phi by density-based update, including OC or gradient-based optim backend

        :param rho_filtered:
        :param drho_dphi:
        :param J:
        :param dJ_drho:
        :return:
        """
        alpha = meta["alpha"]
        beta = self.scheduler.get_beta()

        # the dg0 interpolation of function phi
        phi_dg0 = fem.Function(self.problem.V0)
        phi_dg0.interpolate(phi)
        phi_cells = phi_dg0.x.array  # DG0 values at cell centers
        # compute boundary coefficient for diminish the sensitivity on the boundary
        exp_arg = np.exp(np.clip(-beta * phi_cells, -50.0, 50.0))
        boundary_coef = 4 * exp_arg / (1 + exp_arg) ** 2

        # compute density target and sensitivity
        if self.problem.density_backend is not None:
            objective = ObjectiveResult(value=J, gradient=dJ_drho)
            rho_new = self.problem.density_backend.update(
                design_field=rho_filtered,
                objective=objective,
            )
            delta_rho = rho_new - rho_filtered
            # basic delta_phi computed from delta_rho0
            drho_dphi_nom = drho_dphi * 4 / (alpha * beta)  # gradient normalization
            delta_phi = delta_rho / np.maximum(drho_dphi_nom, 1e-3) * boundary_coef

            #region nucleation control
            if False:
                do_nucleate = (
                        not self.config.nucleation_on_reinit_only
                        or self.reinitialize_current_step
                )
                if do_nucleate:
                    nuc_result = self._generate_hole_nucleation(
                        boundary_coef=boundary_coef,
                        dJ_drho=dJ_drho,
                        drho_dphi=drho_dphi,
                        phi_cells=phi_cells,
                    )
                    if nuc_result.n_nucleated > 0:
                        delta_phi = delta_phi + nuc_result.delta_nuc
                        print(
                            f"  [nucleation] {nuc_result.n_nucleated} holes created | "
                            f"ref={nuc_result.ref_sensitivity:.4e}, "
                            f"thresh={nuc_result.threshold:.4e}"
                        )
            #endregion

            # project Delta phi to the function space and update phi
            delta_phi_fn = solve_l2_projection(phi=self._to_function(delta_phi), V1=self.problem.V1)

            # multiply the boundary coefficient
            phi_new_arr = phi.x.array + delta_phi_fn.x.array
        elif self.problem.density_bridged_backend is not None:
            """
            In this part it will use alpha and beta in meta to compute gradient
            
            note here we use symmetric boundary coefficient for sensitivity 
            """
            # gradient type levelset backend, use beta as gradient
            dJ_dphi_arr = dJ_drho * boundary_coef
            objective = ObjectiveResult(value=J, gradient=dJ_dphi_arr)
            phi_new_arr: np.ndarray = self.problem.density_bridged_backend.update(
                design_field=phi_cells,
                objective=objective,
                dc_drho=dJ_drho,
                alpha=alpha,
                beta=beta,
            )
            phi_new_dg0 = fem.Function(self.problem.V0)
            phi_new_dg0.x.array[:] = phi_new_arr
            phi_new_dg0.x.scatter_forward()
            phi_new_arr = solve_l2_projection(phi_new_dg0, V1=self.problem.V1).x.array
        else:
            raise ValueError(f"Unsupported density backend, both density and density-bridged backend are None")
        # ensure the phi_new in range
        phi_new = fem.Function(self.problem.V1)
        phi_new.x.array[:] = np.clip(phi_new_arr, -1 + 1e-5, 1 - 1e-5)
        phi_new.x.scatter_forward()

        if self.config.filter_levelset_in_density:
            phi_new = self.problem.filter_level_set(phi_new)
        return phi_new

    def _generate_hole_nucleation(
            self,
            boundary_coef: np.ndarray,  # DG0, B(phi), in [0,1]
            dJ_drho: np.ndarray,        # DG0, always <= 0
            drho_dphi: np.ndarray,      # DG0, >= 0
            phi_cells: np.ndarray,      # DG0, phi values at cell centers
    ) -> NucleationResult:
        r"""
        Detect and apply hole nucleation sites on phi_cells,

        Criterion
        ---------
        Interface band :math:`\mathcal{I}`:

        .. math::
            \mathcal{I} = \bigl\{j \mid B_j \cdot \tfrac{d\mathcal{H}}{d\phi_j}
                          > \delta \cdot \max_k(B_k \cdot \tfrac{d\mathcal{H}}{d\phi_k})\bigr\}

        Reference (most negative cast value inside the band):

        .. math::
            s_{\mathrm{ref}} = \min_{j \in \mathcal{I}} \bigl(B_j \cdot \tfrac{\partial J}{\partial\rho_j}\bigr)

        Nucleation condition for candidate cell :math:`i`:

        .. math::
            \tfrac{\partial J}{\partial\rho_i} < r \cdot s_{\mathrm{ref}},
            \quad \tfrac{d\mathcal{H}}{d\phi_i} < \tau_{\mathrm{sat}},
            \quad \phi_i > \phi_{\mathrm{solid}}

        Returns
        -------
        NucleationResult with diagnostic values for logging.
        """
        cfg = self.config
        zero_delta = np.zeros_like(phi_cells)

        # --- interface band on DG0 ---
        # B * drho_dphi: bell-shaped, peaks at interface, zero at saturation
        B_sens = boundary_coef * drho_dphi  # >= 0
        peak_B_sens = np.max(B_sens)
        if peak_B_sens < 1e-12:
            return NucleationResult(zero_delta, 0, 0.0, 0.0)

        interface_mask = B_sens > cfg.nucleation_band_fraction * peak_B_sens

        if not np.any(interface_mask):
            return NucleationResult(zero_delta, 0, 0.0, 0.0)

        # --- reference: most negative B*dJ/drho inside the interface band ---
        # dJ/drho <= 0 everywhere; B >= 0, so B*dJ/drho <= 0.
        # min() gives the most negative value = strongest boundary signal.
        casted_sens = boundary_coef * dJ_drho  # <= 0
        ref = np.min(casted_sens[interface_mask])  # most negative, <= 0
        if ref >= 0.0:
            # degenerate: no negative sensitivity in the band, skip
            return NucleationResult(zero_delta, 0, float(ref), 0.0)

        threshold = cfg.nucleation_factor * ref  # more negative than ref

        # --- saturation guard: only deep-solid cells are candidates ---
        peak_drho_dphi = np.max(drho_dphi)
        sat_threshold = cfg.nucleation_sat_fraction * peak_drho_dphi
        sat_mask = drho_dphi < sat_threshold  # truly saturated

        # --- full nucleation mask ---
        # cell must be: saturated solid, phi > threshold, sensitivity exceeds criterion
        nucleate_mask = (
                sat_mask
                & (phi_cells > cfg.nucleation_phi_threshold)
                & (dJ_drho < threshold)
        )

        n_nucleated = int(np.sum(nucleate_mask))
        if n_nucleated < max(1, int(cfg.nucleation_min_cell_fraction * len(phi_cells))):
            return NucleationResult(zero_delta, 0, float(ref), float(threshold))

        # delta that maps phi_cells[i] → -nucleation_depth on DG0
        delta_nuc = np.zeros_like(phi_cells)
        delta_nuc[nucleate_mask] = -(phi_cells[nucleate_mask] + cfg.nucleation_depth)

        return NucleationResult(n_nucleated, float(ref), float(threshold))

    def _update_levelset(self, phi, J: float, shape_sens: np.ndarray) -> fem.Function:
        beta_fn = fem.Function(self.problem.V0)
        beta_fn.x.array[:] = shape_sens
        beta_cg1 = solve_l2_projection(beta_fn, V1=self.problem.V1)
        phi_new = self.problem.update_level_set(
            phi=phi, J=J, beta=beta_cg1,
        )
        # clip to -1, 1 to avoid extreme values that may cause numerical issue
        phi_new.x.array[:] = np.clip(phi_new.x.array, -1, 1)
        phi_new.x.scatter_forward()
        return phi_new

    def _to_function(self, value: fem.Function | np.ndarray) -> fem.Function:
        """
        Create a function on DG0 space
        :param value:
        :return:
        """
        if isinstance(value, fem.Function):
            return value
        fn = fem.Function(self.problem.V0)
        fn.x.array[:] = np.asarray(value, dtype=fn.x.array.dtype)
        fn.x.scatter_forward()
        return fn
