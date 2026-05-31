"""Driver that orchestrates density/level-set switching with heuristic scheduler."""

from __future__ import annotations

from dataclasses import dataclass
import warnings
import time

import numpy as np
from dolfinx import fem
from typing import NamedTuple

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
from cellgen.optim import optimization_criteria
from cellgen.utils import min_mesh_size, CachedL2Projector
from cellgen.drivers.density_lsm_protocol import DensityLSMProblemProtocol

"""
Problems controls Drivers
Drivers provide interface only 
"""

class _ObjectiveCallingParams(NamedTuple):
    rho_filtered: np.ndarray
    drho_dphi: np.ndarray
    J: float
    dJ_drho: np.ndarray
    shape_sens: np.ndarray
    meta: dict

@dataclass(frozen=True)
class DensityLSMDriverConfig:
    oia_switch_tolerance: float = -0.02  # oia threshold to switch to the better method
    # r in the criterion: nucleate when dJ/drho_i < r * min_j(B_j * dJ/drho_j)
    compare_min_interval: int = 5  # minimum number of iterations between comparisons (to avoid noise)
    # whether filter level-set after density update
    filter_levelset_in_density: bool = False
    use_early_stop: bool = False  # whether to use early stopping in stage 3 when plateau is detected 
    # ====================== Nucleation configs =======================
    hole_nucleation: bool = False  # whether to allow manually hole nucleation in OC density mode
    log_nucleation_info: bool = True  # whether to print nucleation info during optimization
    nucleation_phi_lim: float = 0.98  # prevent nucleation at boundary
    nucleation_depth: int = -0.15     # the phi value to set for nucleated holes, should be negative and not too close to 0 to avoid vanishing holes
    nucleation_factor: float = 1.3    # control \mathcal{K} in the nucleation
    min_nucleation_iter: int = 5      # minimum iteration to allow nucleation (to avoid early-stage noise)
    nucleation_interval: int = 5      # minimum interval to do the next nucleation (during the optimization)
    nucleation_top_frac: float = 0.02 # take top 10% of qualifying candidates by benefit

    nucleation_max_count: int = 100    # absolute cap per nucleation event
    nucleation_min_count: int = 5      # take at least this holes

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
        self._cached_fem_result: _ObjectiveCallingParams | None = None  # tuple result
        self._last_epoch_time = time.perf_counter()
        # pre-compute the switching epoch threshold
        self.lsm_force_switch_threshold = int(
            self.scheduler_cfg.force_switch_threshold * self.scheduler_cfg.max_iterations,
        )
        self._last_nucleate_iteration = -self.config.nucleation_interval  # for controlling nucleation interval
        self._l2_projector = CachedL2Projector(
            V1=self.problem.V1
        )   # create the projector once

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
            if stage != prev_stage and stage == SchedulerStage.HEURISTIC:
                # trigger comparison right after entering heuristic stage to determine the better method
                self.compare_current_step = True
                self._last_compare_iteration = self.scheduler.iteration
            phi_new, J, phi_eval = self.update()  # J is the objective value before updating

            now = time.perf_counter()
            elapsed = now - self._last_epoch_time
            self._last_epoch_time = now
            decision = self.scheduler.step(self.active_update_type, J)
            self.problem.log_epoch(
                method=self.active_update_type,
                phi_fn=phi_eval,
                objective_val=J,
                elapsed=elapsed,
            )
            self.phi = phi_new
            if decision.should_stop and self.config.use_early_stop:
                break
            self._handle_scheduler_decision(decision)
            prev_stage = stage
        self._l2_projector.destroy()  # clean up the projector

    def update(self) -> tuple[fem.Function, float, fem.Function]:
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
            factor=self.problem.config.norm_factor,
            nodal_mask=self.problem.nodal_mask,
        ) if self.reinitialize_current_step else self.phi

        if self._have_cached_fem:
            rho_filtered, drho_dphi_arr, J, dJ_drho, shape_sens, meta = self._cached_fem_result
            self._have_cached_fem = False
        else:
            rho, drho_dphi, meta = self.problem.forward_cast(phi)
            drho_dphi_arr = drho_dphi.x.array
            need_shape_sens = self.active_update_type == UpdateStepType.LEVEL_SET
            rho_filtered, J, dJ_drho, shape_sens = self.problem.optim_target(rho.x.array, return_sens=need_shape_sens)

        obj = _ObjectiveCallingParams(
            rho_filtered, drho_dphi_arr, J, dJ_drho, shape_sens, meta
        )
        phi_act = self._update_with_select(self.active_update_type, phi, obj)
        #region post hole-nucleation
        if (self.config.hole_nucleation and
                not  self._have_cached_fem
                and  self.active_update_type == UpdateStepType.DENSITY):
            phi_dg0 = fem.Function(self.problem.V0)
            phi_dg0.interpolate(phi)
            phi_dg0_arr, nuc = self._hole_nucleation(
                phi=phi_dg0.x.array,rho=obj.rho_filtered, dJ_drho=obj.dJ_drho
            )
            if nuc :
                # re-forward cast and re-compute obj
                phi_act = self._l2_projector.project(self._to_function(phi_dg0_arr))
                rho2, drho_dphi2, meta2 = self.problem.forward_cast(phi_act)
                _, J, dJ_drho2, shape_sens2 = self.problem.optim_target(rho2.x.array, return_sens=True)
                # cache for the next step
                self._cached_fem_result = _ObjectiveCallingParams(
                    rho2.x.array, drho_dphi2.x.array, J, dJ_drho2, shape_sens2, meta2,
                )
                self._have_cached_fem = True

        if self.compare_current_step:
            # update the method of next step (also store cache)
            return self._update_compare(phi, phi_act, obj)
        return phi_act, J, phi

    def _update_with_select(
            self,
            update_type: UpdateStepType,
            phi: fem.Function,
            obj: _ObjectiveCallingParams,
    ) -> fem.Function:
        """Take the necessary result and update type, return new level set function

        :param update_type:
        :param obj: the parameters needed for calling the update function
        :return: phi_new
        """
        if update_type == UpdateStepType.DENSITY:
            # the dg0 interpolation of function phi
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
    ) -> tuple[fem.Function, float, fem.Function]:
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
        need_shape_sens=(self.active_update_type==UpdateStepType.LEVEL_SET)
        res_a = self.problem.optim_target(rho_a.x.array, return_sens=need_shape_sens)
        deltaJ_a = res_a.J - obj.J  # increase of J after taking a step of active method

        # ========== 1. switch to inactive method if OIA is good enough ================
        inactive_update_type = UpdateStepType.DENSITY if (
                self.active_update_type is UpdateStepType.LEVEL_SET
        ) else UpdateStepType.LEVEL_SET
        phi_ina = self._update_with_select(
            update_type=inactive_update_type, phi=phi, obj=obj,
        )
        # 2. Evaluate FEM for trial step
        rho_i, drho_dphi_i, meta_i = self.problem.forward_cast(phi_ina)
        res_i = self.problem.optim_target(rho=rho_i.x.array, return_sens=(not need_shape_sens))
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
            return phi_ina, obj.J, phi
        else:
            self._cached_fem_result = _ObjectiveCallingParams(
                rho_filtered=res_a.rho_filtered,
                drho_dphi=drho_dphi_a.x.array,
                J=res_a.J,
                dJ_drho=res_a.dJ_drho,
                shape_sens=res_a.beta,
                meta=meta_a,
            )
            return phi_act, obj.J, phi

    def _update_density(self,
                        phi: fem.Function,
                        rho_filtered: np.ndarray,
                        drho_dphi: np.ndarray, J: float,
                        dJ_drho: np.ndarray,
                        meta: dict,
                        ) -> fem.Function:
        r"""
        Update phi by density-based update, including OC or gradient-based optim backend

        .. note::
            in real case, if we interpolate \delta \phi into cg1 first,
                the result will be smoother, but to keep consistency with derivative transfer,
                we just add and interpolate phi_dg0 to cg1 space.

        :param rho_filtered:
        :param drho_dphi:
        :param J:
        :param dJ_drho:
        :return:
        """
        alpha = meta["alpha"]
        beta = self.scheduler.get_beta()
        phi_dg0_fn = fem.Function(self.problem.V0)
        phi_dg0_fn.interpolate(phi)

        element_mask = self.problem.elem_mask
        nodal_mask = self.problem.nodal_mask
        phi_cells = phi_dg0_fn.x.array # DG0 values at cell centers
        rho_filtered = rho_filtered[element_mask]     # masked rho
        drho_dphi = drho_dphi[element_mask]           # masked drho_dphi
        dJ_drho = dJ_drho[element_mask]

        # compute boundary coefficient for diminish the sensitivity on the boundary
        phi_design = phi_cells[element_mask]

        # compute density target and sensitivity
        if self.problem.density_backend is not None:
            exp_arg = np.exp(np.clip(-beta * phi_design, -50.0, 50.0))
            boundary_coef = 4 * exp_arg / (1 + exp_arg) ** 2
            objective = ObjectiveResult(value=J, gradient=dJ_drho)
            rho_new = self.problem.density_backend.update(
                design_field=rho_filtered,
                objective=objective,
            )
            delta_rho = rho_new - rho_filtered
            # basic delta_phi computed from delta_rho0
            drho_dphi_nom = drho_dphi * 4 / (alpha * beta)  # gradient normalization
            delta_phi = delta_rho / np.maximum(drho_dphi_nom, 1e-3) * boundary_coef
            # compute new phi in dg0 space
            phi_new_design = phi_design + delta_phi
        elif self.problem.density_bridged_backend is not None:
            """
            In this part it will use alpha and beta in meta to compute gradient
            
            note here we use symmetric boundary coefficient for sensitivity 
            """
            # use a smaller beta to feed into optimizer to ensure a smoother gradient
            beta_g = 8
            exp_arg = np.exp(np.clip(-beta_g * phi_design, -50.0, 50.0))
            boundary_coef = 4 * exp_arg / (1 + exp_arg) ** 2
            # drho_dphi_nom =  drho_dphi * 4 / (alpha * beta_g)  # gradient normalization 
            dJ_dphi_arr = dJ_drho * boundary_coef  
            objective = ObjectiveResult(value=J, gradient=dJ_dphi_arr)
            phi_new_design: np.ndarray = self.problem.density_bridged_backend.update(
                design_field=phi_design,
                objective=objective,
                dc_drho=dJ_drho,
                alpha=1.0,   # use 1.0 as the alpha 
                beta=beta_g,
            )
        else:
            raise ValueError(f"Unsupported density backend, both density and density-bridged backend are None")
        # ensure the phi_new in range
        phi_new_dg0 = phi_cells # use original phi
        phi_new_dg0[element_mask] = np.clip(phi_new_design, -1 + 1e-5, 1 - 1e-5)
        phi_updated = self._l2_projector.project(self._to_function(phi_new_dg0))
        phi_new = fem.Function(self.problem.V1)
        phi_new.x.array[:] = phi.x.array
        phi_new.x.array[nodal_mask] = phi_updated.x.array[nodal_mask]
        if self.config.filter_levelset_in_density:
            phi_new = self.problem.filter_level_set(phi_new)
        return phi_new

    def _update_levelset(self, phi, J: float, shape_sens: np.ndarray) -> fem.Function:
        """
        Update the level set field
        :param phi:
        :param J:
        :param shape_sens:
        :return:
        """
        nodal_mask = self.problem.nodal_mask

        beta_fn = fem.Function(self.problem.V0)
        beta_fn.x.array[:] = shape_sens
        beta_cg1 = self._l2_projector.project(beta_fn)
        phi_updated = self.problem.update_level_set(
            phi=phi, J=J, beta=beta_cg1,
        )
        phi_new = fem.Function(self.problem.V1)
        phi_new.x.array[:] = np.clip(phi.x.array, -1, 1)   # initial state
        phi_new.x.array[nodal_mask] = np.clip(phi_updated.x.array[nodal_mask], -1, 1)  # update on design mask only
        # clip to -1, 1 to avoid extreme values that may cause numerical issue
        phi_new.x.scatter_forward()
        return phi_new

    def _hole_nucleation(self, phi, rho, dJ_drho) -> tuple[np.ndarray, bool]:
        iteration = self.scheduler.iteration
        sch_cfg = self.scheduler_cfg
        if (self.scheduler.stage != SchedulerStage.DENSITY
                or self.scheduler.iteration > sch_cfg.density_iteration_prop * sch_cfg.max_iterations
                or iteration < self.config.min_nucleation_iter
                or self._last_nucleate_iteration + self.config.nucleation_interval > iteration):
            return phi, False

        cfg = self.config
        p = self.problem.config.penalty
        Lmbda = optimization_criteria(
            rho=rho, dc_drho=dJ_drho,
            elem_vols=self.problem.elem_vols,
            vol_frac=self.problem.config.vol_frac,
            zeta=0.2,
        )
        F_e = cfg.nucleation_factor * (-rho / p * dJ_drho) - Lmbda
        candidate_mask = (F_e < 0) & (phi > cfg.nucleation_phi_lim)
        n_candidates = int(np.sum(candidate_mask))

        # Too few → likely oscillation noise, skip
        if n_candidates * cfg.nucleation_top_frac < cfg.nucleation_min_count:
            return phi, False

        candidate_idx = np.where(candidate_mask)[0]
        sorted_idx = candidate_idx[np.argsort(F_e[candidate_idx])]  # most negative first

        n_select = min(
            max(int(n_candidates * cfg.nucleation_top_frac), cfg.nucleation_min_count),
            cfg.nucleation_max_count,
        )
        selected_idx = sorted_idx[:n_select]
        phi_new = phi.copy()
        phi_new[selected_idx] = cfg.nucleation_depth

        ref_sens = float(np.min(-rho / p * dJ_drho))
        print(f"  Nucleating {n_select}/{n_candidates} candidates "
              f"(ref_sens={ref_sens:.2e}, threshold={Lmbda:.2e})")
        self._last_nucleate_iteration = iteration
        return phi_new, True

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
