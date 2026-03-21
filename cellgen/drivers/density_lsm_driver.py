"""Driver that orchestrates density/level-set switching with heuristic scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import warnings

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
from enum import Enum

"""
Problems controls Drivers

Drivers provide interface only 
"""
@dataclass
class DensityLSMDriverConfig:
	# tolerance for compute oia between two methods for switching
	oia_accept_tolerance: float = 0.0      # max oia accept tolerance
	oia_switch_tolerance: float = -0.015   # oia threshold to switch to the better method

class UpdateMethodType(Enum):
	DENSITY = "density"
	LEVEL_SET = "level_set"

class DensityLSMDriver:
	"""Three-stage driver coordinating density bridge and velocity updates."""

	def __init__(
		self,
		*,
		problem: DensityLSMProblemProtocol,
		phi_init: fem.Function,
		config: DensityLSMDriverConfig | None = None,
		on_epoch: Callable[[int, fem.Function, fem.Function | None, float], None] | None = None,
	) -> None:
		self.problem = problem
		self.config = config or DensityLSMDriverConfig()
		self.scheduler: DensityLSMScheduler = problem.scheduler
		self.scheduler_cfg: DensityLSMSchedulerConfig = self.scheduler.config

		# ================= We store both rho and phi and update simultaneously ===========================
		self.phi: fem.Function = phi_init
		rho_init, drho_dphi, _ = self.problem.forward_cast(self.phi)
		self.rho: fem.Function | None = rho_init  	# start with density field for initial objective evaluation

		# the actual update type used in the backend may differ in switching
		self.active_update_type = UpdateMethodType.DENSITY # using density | lsm based update
		self.prev_update_type = UpdateMethodType.DENSITY   #
		self.compare_current_step = False

		# flag for permanently switch to lsm in stage 3 once plateau is detected or forced switch
		self.lsm_committed: bool = False
		self._last_J: float | None = None
		self.on_epoch = on_epoch

		# pre-compute the switching epoch threshold
		self.lsm_force_switch_threshold = int(
			self.scheduler_cfg.force_switch_threshold * self.scheduler_cfg.max_iterations,
		)

	def run(self) -> None:
		"""Execute the staged optimization loop."""
		max_iters = self.scheduler.config.max_iterations
		prev_stage: SchedulerStage | None = None

		while self.scheduler.iteration < max_iters:
			stage = self.scheduler.stage
			if stage != prev_stage:
				if stage == SchedulerStage.HEURISTIC:
					# reset to density updates on stage 1 entry to ensure valid objective/gradient
					self.compare_current_step = True
				prev_stage = stage

			if stage == SchedulerStage.DENSITY:
				objective_val = self._run_stage1_epoch()
			elif stage == SchedulerStage.LEVEL_SET:
				objective_val = self._run_stage2_epoch()
			else:
				objective_val = self._run_stage3_epoch()

			step_type = UpdateStepType.DENSITY if self._density_update else UpdateStepType.LEVEL_SET
			decision = self.scheduler.step(step_type, objective_val)

			self._handle_scheduler_decision(decision)
			if self.on_epoch is not None:
				self.on_epoch(self.scheduler.iteration, self.phi, self.rho, objective_val)

	# ------------------- scheduler decision handlers ------------------------------
	def _handle_scheduler_decision(self, decision: SchedulerDecision) -> None:
		epoch_num = self.scheduler.iteration
		self.prev_update_type = self.active_update_type
		self.active_update_type = UpdateMethodType.LEVEL_SET if self._lsm_active else UpdateMethodType.DENSITY

		if self.scheduler.stage == SchedulerStage.DENSITY:
			# no comparison needed in stage 1, always use density updates
			self.active_update_type = UpdateMethodType.DENSITY
			self.compare_current_step = False
		elif self.scheduler.stage == SchedulerStage.HEURISTIC:
			# switch only by compare
			self.compare_current_step = decision.should_reinitialize or decision.plateau

		else:
			# for self.scheduler.stage == SchedulerStage.LEVEL_SET
			# switch by plateau / force switch or compare
			switch = decision.plateau or (epoch_num >= self.lsm_force_switch_threshold)
			if self.active_update_type == UpdateMethodType.LEVEL_SET:
				self.compare_current_step = False
				self.lsm_committed = True
			elif switch:
				# switch the updating method permanently to lsm
				self.active_update_type = UpdateMethodType.LEVEL_SET
				self.compare_current_step = False
				self.lsm_committed = True
			else:
				# still compare at every reinitialize
				self.compare_current_step = decision.should_reinitialize

	# --------------------------- epoch runners ---------------------------
	def _run_stage1_epoch(self) -> float:
		"""Run one epoch of the density-bridge path (backend dependent)."""
		self._density_update = True
		objective_val, shape_sens = self._evaluate_density_path()

		active_update_type
		if self._should_reinitialize and self.rho is not None:
			self.phi = self.problem.backward_cast(self.rho)
			self._should_reinitialize = False

		if shape_sens is not None:
			self._last_shape_sensitivity = shape_sens
		return objective_val


	def _run_stage2_epoch(self) -> float:
		if self._lsm_active:
			objective_val = self._run_lsm_epoch()
		else:
			objective_val = self._run_stage1_epoch()
		return objective_val

	def _run_stage3_epoch(self) -> float:

		if self._s3_committed:

		# forced density-bridge until first plateau in stage 3
		objective_val = self._run_stage1_epoch()
		return objective_val

	# --------------------------- path evaluations ---------------------------
	def _evaluate_density_path(self) -> tuple[float, Optional[np.ndarray | fem.Function]]:
		"""Compute objective/gradient via density bridge and apply backend update."""

		self.rho = self._to_function(updated_rho)

		rho_filtered_post, J_post, dJ_drho_post, shape_sens_post = self.problem.optim_target(self.rho)
		self._last_objective = ObjectiveResult(objective=J_post, gradient=dJ_drho_post)
		self._last_shape_sensitivity = shape_sens_post

		# compute the
		objective_val = np.sum(self._last_objective.objective)
		self._last_J = objective_val
		return objective_val, shape_sens_post

	# --------------------------- comparisons and switching ---------------------------
	def _update_density(self, drho_dphi) -> None:
		# compute density target and sensitivity
		rho_filtered, J, dJ_drho, shape_sens = self.problem.optim_target(self.rho)
		backend_type:OptimBackendType = self.problem.density_backend.backend_type

		if backend_type == "density":
			objective = ObjectiveResult(objective=J, gradient=dJ_drho)
			rho_new = self.problem.density_backend.update(
				design_field=rho_filtered,
				objective=objective,
			)
			self.rho = self._to_function(rho_new)
		elif backend_type == "level_set":
			# gradient type levelset backend, use beta as gradient
			dJ_dphi = self._to_function(dJ_drho * drho_dphi)
			objective = ObjectiveResult(objective=J, gradient=dJ_dphi)
			phi_new = self.problem.density_backend.update(
				design_field=self.phi,
				objective=objective,
			)
			self.phi = phi_new
		else:
			raise ValueError(f"Unsupported density backend type: {backend_type}")

	def _update_levelset(self) -> None:
		# cast the levelset to density each time
		self.rho, _, _ = self.problem.forward_cast(self.phi)
		rho_filtered, J, _, shape_sens = self.problem.optim_target(self.rho)
		phi_new = self.problem.update_level_set(
			phi=self.phi, J=J, beta=shape_sens,
		)
		self.phi = phi_new

	def _update_with_comparison(self) -> None:
		"""
		Single comparison before entering stage 2 to set initial active path.
		"""
		rho_arr, J, dJ_drho, shape_sens = self.problem.optim_target(self.rho)
		obj = ObjectiveResult(objective=J, gradient=dJ_drho)

		rho_new = self.problem.density_backend.update(
			design_field=rho_arr, objective=obj
		)

		if self._last_J is not None:


		score = oia(density_delta, lsm_delta)
		if score < -self.config.oia_tolerance:
			self._lsm_active = True
		elif score > self.config.oia_tolerance:
			self._lsm_active = False
		self._density_update = not self._lsm_active

	# def _check_stage3_switch(self, decision: SchedulerDecision) -> None:
	# 	cfg = self.scheduler.config
	# 	force = (
	# 		self.scheduler.iteration >= cfg.force_switch_threshold * self.scheduler.config.max_iterations
	# 		and self._s3_plateau_count == 0
	# 	)
	# 	if force:
	# 		self.forced_switch_warning = True
	# 		warnings.warn(
	# 			f"Stage 3 forced LSM switch at iter {self.scheduler.iteration} "
	# 			f"({self.scheduler.iteration / self.scheduler.config.max_iterations:.0%} of budget) "
	# 			"without detecting a plateau. Result quality may be degraded."
	# 		)
	# 		self._commit_s3_lsm()
	# 		return
	#
	# 	if decision.plateau:
	# 		self._s3_plateau_count += 1
	# 		self._commit_s3_lsm()

	def _commit_s3_lsm(self) -> None:
		"""
		the stage 3 plateau detect, commit and switch to lsm permanently
		:return:
		"""
		self._density_update = False

	def _to_function(self, value: fem.Function | np.ndarray) -> fem.Function:
		if isinstance(value, fem.Function):
			return value
		fn = fem.Function(self.problem.V0)
		fn.x.array[:] = np.asarray(value, dtype=fn.x.array.dtype)
		fn.x.scatter_forward()
		return fn

