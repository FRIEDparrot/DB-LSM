"""Driver that orchestrates density/level-set switching with heuristic scheduler."""

from __future__ import annotations

from dataclasses import dataclass
import warnings
import time

import numpy as np
from dolfinx import fem

from cellgen.interfaces import DensityLSMProblemProtocol
from cellgen.metrics import oia
from cellgen.optim.optim_backends import ObjectiveResult, OptimBackendType
from cellgen.schedulers.density_lsm_scheduler import (
    DensityLSMScheduler,
    DensityLSMSchedulerConfig,
    SchedulerDecision,
    SchedulerStage,
    UpdateStepType,
)
from cellgen.sdf import normalize_levelset
from cellgen.utils import solve_l2_projection, min_mesh_size

"""
Problems controls Drivers

Drivers provide interface only 
"""


@dataclass
class DensityLSMDriverConfig:
    # tolerance for compute oia between two methods for switching
    oia_switch_tolerance: float = -0.03  # oia threshold to switch to the better method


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
        self.last_update_type = UpdateStepType.DENSITY  # previous actual update type

        self.compare_current_step = False
        self.reinitialize_current_step = False

        # flag for permanently switch to lsm in stage 3 once plateau is detected or forced switch
        self.lsm_committed: bool = False
        self._last_J: float | None = None
        self._have_cached_fem = False  # a flag to set if there is cached result for calling
        self._cached_fem_result = None  # tuple result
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

        if self.scheduler.stage == SchedulerStage.DENSITY:
            # no comparison needed in stage 1, always use density updates
            self.active_update_type = UpdateStepType.DENSITY
            self.compare_current_step = False
        elif self.scheduler.stage == SchedulerStage.HEURISTIC:
            # switch when reinitialize or reach a plateau
            self.compare_current_step = decision.plateau or decision.should_compare
        else:
            # for self.scheduler.stage == SchedulerStage.LEVEL_SET
            # switch by plateau / force switch or compare
            exceed_switch_epoch = epoch_num >= self.lsm_force_switch_threshold
            switch = decision.plateau or exceed_switch_epoch
            if self.active_update_type == UpdateStepType.LEVEL_SET:
                self.compare_current_step = False
                self.lsm_committed = True
            elif switch:
                # switch the updating method permanently to lsm
                self.active_update_type = UpdateStepType.LEVEL_SET
                self.compare_current_step = False
                self.lsm_committed = True
                if exceed_switch_epoch:
                    warnings.warn(
                        f"Stage 3 forced LSM switch at iter {self.scheduler.iteration} "
                        f"({self.scheduler.iteration / self.scheduler.config.max_iterations:.0%} of budget) "
                        "without detecting a plateau. Result quality may be degraded."
                    )
            else:
                # compare at plateau or the every reinitialize step
                self.compare_current_step = decision.plateau or decision.should_reinitialize

        # reinitialize whenever scheduler signals or compare needed
        self.reinitialize_current_step = (
                decision.should_reinitialize or self.compare_current_step
        )

    def run(self) -> None:
        """Execute the staged optimization loop.

        ### Concepts / Structures
        - **Loop** : One loop contains multiple epochs, and loop will run until reinitialize flag set to true
        - **Epoch** : One epoch is one optimization step, the epoch structure is different for the
            2 types of density-based update. e.g. the forward cast frequency would be different
        """
        max_iters = self.scheduler.config.max_iterations
        prev_stage: SchedulerStage | None = None

        while self.scheduler.iteration < max_iters:
            stage = self.scheduler.stage
            if stage != prev_stage:
                if stage == SchedulerStage.HEURISTIC:
                    # reset to density updates on stage 1 entry to ensure valid objective/gradient
                    self.compare_current_step = True

            # get the latest J and
            self.phi, J = self.update()
            self._last_J = J
            rho_log, _, _ = self.problem.forward_cast(self.phi)
            elapsed = time.time() - self._last_epoch_time
            self._last_epoch_time = time.time()
            decision = self.scheduler.step(self.active_update_type, J)
            self.problem.log_epoch(
                method=self.last_update_type,
                phi_fn=self.phi,
                rho_fn=rho_log,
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
        type_switch = self.compare_current_step or (self.last_update_type is not self.active_update_type)
        if self.reinitialize_current_step or type_switch:
            self.phi = normalize_levelset(self.phi, h_min=self.h_min)

        rho, drho_dphi, meta = self.problem.forward_cast(self.phi)

        # compute fem to compute current objective and derivative
        if self._have_cached_fem:
            rho_filtered, J, dJ_drho, shape_sens = self._cached_fem_result
            self._have_cached_fem = False
        else:
            rho_filtered, J, dJ_drho, shape_sens = self.problem.optim_target(rho.x.array)

        # do compare logics
        if self.compare_current_step and self._last_J is not None:
            phi_trial = self._update_cmp(rho_filtered, drho_dphi.x.array, J, dJ_drho, shape_sens)
            if phi_trial is not None:
                return phi_trial, J

        self.last_update_type = self.active_update_type
        if self.active_update_type == UpdateStepType.DENSITY:
            return self._update_density(rho_filtered, drho_dphi.x.array, J, dJ_drho), J
        elif self.active_update_type == UpdateStepType.LEVEL_SET:
            return self._update_levelset(J, shape_sens), J
        else:
            raise ValueError(f"Update method {self.active_update_type} is not supported")

    # --------------------------- comparisons and switching ---------------------------
    def _update_cmp(self,
                    rho_filtered: np.ndarray,
                    drho_dphi: np.ndarray,
                    J: float,
                    dJ_drho: np.ndarray,
                    shape_sens: np.ndarray) -> fem.Function | None:
        """
        try inactive update and do at most 2 more FEM process
        :param rho_filtered:
        :param drho_dphi:
        :param J:
        :param dJ_drho:
        :param shape_sens:
        :return:
    		rho_new if new type of step is accepted

        """
        inactive_update_type = UpdateStepType.DENSITY if (
                self.active_update_type is UpdateStepType.LEVEL_SET
        ) else UpdateStepType.LEVEL_SET
        deltaJ_a = J - self._last_J
        # 1. Generate trial step using inactive method
        if inactive_update_type == UpdateStepType.DENSITY:
            phi_trial = self._update_density(rho_filtered, drho_dphi, J, dJ_drho)
        else:
            phi_trial = self._update_levelset(J, shape_sens)

        # 2. Evaluate FEM for trial step
        rho_i, dJ_drho_i, _ = self.problem.forward_cast(phi_trial)
        rho_filtered, J_i, dJ_drho_i, shape_sens_i = self.problem.optim_target(
            rho=rho_i.x.array
        )
        deltaJ_i = J_i - J

        # 3. Compare & Switch logics
        if deltaJ_i < 0:
            # Cache results for next FEM computation
            self._have_cached_fem = True
            # save J_i in cache (!!!NEVER return J_i since the J is always current step result,
            #     but J_i took a step further, so we cache it)
            self._cached_fem_result = (rho_filtered, J_i, dJ_drho_i, shape_sens_i)

            # Update the history
            self.last_update_type = inactive_update_type

            switch = oia(deltaJ_i, deltaJ_a) <= self.config.oia_switch_tolerance
            if switch:
                self.active_update_type = inactive_update_type
            return phi_trial

        # --- Reject Inactive Step ---
        return None

    def _update_density(self,
                        rho_filtered: np.ndarray,
                        drho_dphi: np.ndarray, J: float, dJ_drho: np.ndarray) \
            -> fem.Function:
        # compute density target and sensitivity
        backend_type: OptimBackendType = self.problem.density_backend.backend_type
        if backend_type == "density":
            objective = ObjectiveResult(objective=J, gradient=dJ_drho)
            rho_new = self.problem.density_backend.update(
                design_field=rho_filtered,
                objective=objective,
            )
            delta_rho = rho_new - rho_filtered
            delta_phi = delta_rho / np.maximum(drho_dphi, 1e-8)
            # project Delta phi to the function space and update phi
            delta_phi_fn = solve_l2_projection(phi=self._to_function(delta_phi), V1=self.problem.V1)
            phi_new = fem.Function(self.problem.V1)
            phi_new.x.array[:] = np.clip(self.phi.x.array + delta_phi_fn.x.array, -1, 1)
            phi_new.x.scatter_forward()
            return phi_new

        elif backend_type == "level_set":
            # gradient type levelset backend, use beta as gradient
            dJ_dphi = solve_l2_projection(self._to_function(dJ_drho * drho_dphi), V1=self.problem.V1)
            objective = ObjectiveResult(objective=J, gradient=dJ_dphi)
            phi_new = self.problem.density_backend.update(
                design_field=self.phi,
                objective=objective,
            )
            # ensure the phi_new in range
            phi_new.x.array[:] = np.clip(phi_new.x.array, -1, 1)
            phi_new.x.scatter_forward()
            return phi_new
        else:
            raise ValueError(f"Unsupported density backend type: {backend_type}")

    def _update_levelset(self, J: float, shape_sens: np.ndarray) -> fem.Function:
        beta_fn = fem.Function(self.problem.V0)
        beta_fn.x.array[:] = shape_sens
        beta_cg1 = solve_l2_projection(beta_fn, V1=self.problem.V1)
        phi_new = self.problem.update_level_set(
            phi=self.phi, J=J, beta=beta_cg1,
        )
        return phi_new

    def _commit_s3_lsm(self) -> None:
        """
        the stage 3 plateau detect, commit and switch to lsm permanently
        :return:
        """
        self._density_update = False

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
