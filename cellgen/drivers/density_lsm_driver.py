"""Driver that orchestrates density/level-set switching with heuristic scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import warnings

import numpy as np
from dolfinx import fem

from cellgen.interfaces import DensityLSMProblemProtocol
from cellgen.metrics import oia
from cellgen.optim.optim_backends import ObjectiveResult
from cellgen.schedulers.density_lsm_scheduler import (
	DensityLSMScheduler,
	SchedulerDecision,
	SchedulerStage,
	UpdateStepType,
)

"""
Problems controls Drivers

Drivers provide interface only 
"""
@dataclass
class DensityLSMDriverConfig:
	oia_tolerance: float = 0.015
	consecutive_cv_excess_limit: int = 2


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
		self.scheduler: DensityLSMScheduler = problem.scheduler
		self.config = config or DensityLSMDriverConfig()

		self.phi: fem.Function = phi_init
		rho_init, drho_dphi, _ = self.problem.forward_cast(self.phi)
		self.rho: fem.Function | None = rho_init  	# start with density field for initial objective evaluation

		# initialize the state variables
		self._lsm_active: bool = False
		self._s3_plateau_count: int = 0
		self._s3_committed: bool = False
		self.forced_switch_warning: bool = False
		self._density_update: bool = True
		self._should_reinitialize: bool = False
		self._last_shape_sensitivity: Optional[np.ndarray | fem.Function] = None
		self._last_J: float | None = None
		self._prev_J: float | None = None
		self._stage2_initialized: bool = False
		self._last_objective: ObjectiveResult | None = None
		self.on_epoch = on_epoch

	def run(self) -> None:
		"""Execute the staged optimization loop."""
		max_iters = self.scheduler.config.max_iterations
		prev_stage: SchedulerStage | None = None

		while self.scheduler.iteration < max_iters:
			self._prev_J = self._last_J
			stage = self.scheduler.stage
			if stage != prev_stage:
				self._handle_stage_entry(stage)
				prev_stage = stage

			if stage == SchedulerStage.HEURISTIC:
				objective_val = self._run_heuristic_epoch()
			elif stage == SchedulerStage.LEVEL_SET:
				objective_val = self._run_stage3_epoch()
			else:
				objective_val = self._run_density_epoch()

			step_type = UpdateStepType.DENSITY if self._density_update else UpdateStepType.LEVEL_SET
			decision = self.scheduler.step(step_type, objective_val)
			self._handle_post_decision(decision)
			if self.on_epoch is not None:
				self.on_epoch(self.scheduler.iteration, self.phi, self.rho, objective_val)

	# --------------------------- stage handlers ---------------------------
	def _handle_stage_entry(self, stage: SchedulerStage) -> None:
		if stage == SchedulerStage.DENSITY:
			self._lsm_active = False
			self._density_update = True
		elif stage == SchedulerStage.HEURISTIC:
			self._lsm_active = False
			self._density_update = True
			self._s3_committed = False
			if not self._stage2_initialized:
				self._initial_stage2_comparison()
				self._stage2_initialized = True
		elif stage == SchedulerStage.LEVEL_SET:
			self._lsm_active = False
			self._density_update = True
			self._s3_plateau_count = 0
			self._s3_committed = False

	# --------------------------- epoch runners ---------------------------
	def _run_density_epoch(self) -> float:
		"""Run one epoch of the density-bridge path (backend dependent)."""
		self._ensure_rho()
		self._density_update = True
		objective_val, shape_sens = self._evaluate_density_path()

		if self._should_reinitialize and self.rho is not None:
			self.phi = self.problem.backward_cast(self.rho)
			self._should_reinitialize = False

		if shape_sens is not None:
			self._last_shape_sensitivity = shape_sens
		return objective_val

	def _run_heuristic_epoch(self) -> float:
		if self._lsm_active:
			objective_val = self._run_lsm_epoch()
		else:
			objective_val = self._run_density_epoch()
		return objective_val

	def _run_stage3_epoch(self) -> float:
		if self._s3_committed:
			return self._run_lsm_epoch()
		# forced density-bridge until first plateau in stage 3
		objective_val = self._run_density_epoch()
		return objective_val

	# --------------------------- path evaluations ---------------------------
	def _evaluate_density_path(self) -> tuple[float, Optional[np.ndarray | fem.Function]]:
		"""Compute objective/gradient via density bridge and apply backend update."""
		rho_filtered_arr, J, dJ_drho, shape_sens = self.problem.optim_target(self.rho)
		objective_pre = ObjectiveResult(objective=J, gradient=dJ_drho)
		updated_rho = self.problem.density_backend.update(
			design_field=rho_filtered_arr,
			objective=objective_pre,
		)
		self.rho = self._to_function(updated_rho)

		rho_filtered_post, J_post, dJ_drho_post, shape_sens_post = self.problem.optim_target(self.rho)
		self._last_objective = ObjectiveResult(objective=J_post, gradient=dJ_drho_post)
		self._last_shape_sensitivity = shape_sens_post
		objective_val = self._reduce_objective(self._last_objective)
		self._last_J = objective_val
		return objective_val, shape_sens_post

	def _run_lsm_epoch(self) -> float:
		"""Run one epoch of pure level-set velocity update."""
		self._ensure_rho()
		self._density_update = False
		_, J_field, _, shape_sens = self.problem.optim_target(self.rho)

		if shape_sens is None:
			raise RuntimeError("Shape sensitivity is required for LSM update.")

		self.phi = self.problem.update_level_set(
			phi=self.phi,
			J=J_field,
			beta=shape_sens,
		)
		self._cast_phi_to_rho()
		rho_filtered_arr, J, dJ_drho, shape_sens = self.problem.optim_target(self.rho)
		objective = ObjectiveResult(objective=J, gradient=dJ_drho)
		self._last_objective = objective
		self._last_shape_sensitivity = shape_sens

		objective_val = self._reduce_objective(objective)
		self._last_J = objective_val
		return objective_val

	# --------------------------- comparisons and switching ---------------------------
	def _initial_stage2_comparison(self) -> None:
		"""Single comparison before entering stage 2 to set initial active path."""
		density_delta = self._project_density_delta()
		lsm_delta = self._project_lsm_delta()

		score = oia(density_delta, lsm_delta)
		if score < -self.config.oia_tolerance:
			self._lsm_active = True
		elif score > self.config.oia_tolerance:
			self._lsm_active = False
		self._density_update = not self._lsm_active

	def _handle_post_decision(self, decision: SchedulerDecision) -> None:
		# Stage 2 plateau-driven comparison (driver decides)
		if decision.stage == SchedulerStage.HEURISTIC and decision.plateau:
			density_delta = self._project_density_delta()
			lsm_delta = self._project_lsm_delta()
			score = oia(density_delta, lsm_delta)
			if score < -self.config.oia_tolerance:
				self._lsm_active = True
			elif score > self.config.oia_tolerance:
				self._lsm_active = False
			self._density_update = not self._lsm_active
		else:
			self._density_update = not self._lsm_active if decision.stage == SchedulerStage.HEURISTIC else self._density_update

		# Stage 3 commit logic
		if decision.stage == SchedulerStage.LEVEL_SET and not self._s3_committed:
			if decision.plateau:
				self._commit_lsm()
				return
			self._check_stage3_switch(decision)

		# reinit flag propagated
		self._should_reinitialize = decision.should_reinitialize

		# Beta remains scheduler-controlled; no shrink/rollback triggered from driver

	def _check_stage3_switch(self, decision: SchedulerDecision) -> None:
		cfg = self.scheduler.config
		force = (
			self.scheduler.iteration >= cfg.force_switch_threshold * self.scheduler.config.max_iterations
			and self._s3_plateau_count == 0
		)
		if force:
			self.forced_switch_warning = True
			warnings.warn(
				f"Stage 3 forced LSM switch at iter {self.scheduler.iteration} "
				f"({self.scheduler.iteration / self.scheduler.config.max_iterations:.0%} of budget) "
				"without detecting a plateau. Result quality may be degraded."
			)
			self._commit_lsm()
			return

		if decision.plateau:
			self._s3_plateau_count += 1
			self._commit_lsm()

	def _commit_lsm(self) -> None:
		self._lsm_active = True
		self._s3_committed = True
		self._density_update = False

	# --------------------------- helpers ---------------------------
	def _ensure_rho(self) -> None:
		if self.rho is None:
			self._cast_phi_to_rho()

	def _cast_phi_to_rho(self) -> fem.Function:
		rho_result = self.problem.forward_cast(self.phi)
		self.rho = self._extract_rho(rho_result)
		return self.rho

	def _reduce_objective(self, objective: ObjectiveResult) -> float:
		obj = objective.objective
		if isinstance(obj, np.ndarray):
			return float(np.sum(obj))
		try:
			return float(obj)
		except Exception:
			return float(np.sum(np.asarray(obj)))

	def _project_density_delta(self) -> float:
		"""Simulate one density-bridge step (no state mutation)."""
		self._ensure_rho()
		rho_clone = self._clone_function(self.rho)
		rho_filtered_arr, J, dJ_drho, _ = self.problem.optim_target(rho_clone)
		objective_before = float(np.sum(J))

		objective = ObjectiveResult(objective=J, gradient=dJ_drho)
		rho_new = self.problem.density_backend.update(
			design_field=rho_filtered_arr,
			objective=objective,
		)
		rho_new_fn = self._to_function(rho_new)
		_, J_after, _, _ = self.problem.optim_target(rho_new_fn)
		objective_after = float(np.sum(J_after))
		return objective_after - objective_before

	def _project_lsm_delta(self) -> float:
		"""Simulate one velocity-driven step (no state mutation)."""
		self._ensure_rho()
		rho_filtered, J_before, _, shape_sens = self.problem.optim_target(self.rho)
		if shape_sens is None:
			return 0.0

		phi_clone = self._clone_function(self.phi)
		phi_new = self.problem.update_level_set(phi_clone, J_before, shape_sens)
		rho_new = self._extract_rho(self.problem.forward_cast(phi_new))
		_, J_after, _, _ = self.problem.optim_target(rho_new)
		objective_before = float(np.sum(J_before))
		objective_after = float(np.sum(J_after))
		return objective_after - objective_before

	@property
	def last_objective(self) -> ObjectiveResult | None:
		"""Return the latest objective result (objective + gradient)."""
		return self._last_objective

	@staticmethod
	def _clone_function(fn: fem.Function) -> fem.Function:
		clone = fem.Function(fn.function_space)
		clone.x.array[:] = fn.x.array[:]
		clone.x.scatter_forward()
		return clone

	def _extract_rho(self, rho_obj: fem.Function | tuple | None) -> fem.Function | None:
		if rho_obj is None:
			return None
		if isinstance(rho_obj, tuple):
			return rho_obj[0]
		return rho_obj

	def _to_function(self, value: fem.Function | np.ndarray) -> fem.Function:
		if isinstance(value, fem.Function):
			return value
		fn = fem.Function(self.problem.V0)
		fn.x.array[:] = np.asarray(value, dtype=fn.x.array.dtype)
		fn.x.scatter_forward()
		return fn

