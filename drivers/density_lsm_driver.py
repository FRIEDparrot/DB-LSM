"""Driver that orchestrates density/level-set switching with heuristic scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import warnings

import numpy as np
from dolfinx import fem

from cellgen.interfaces import DensityLSMProblemProtocol
from cellgen.metrics import oia, topology_activity_index
from cellgen.optim.lsm import update_level_set
from cellgen.optim.optim_backends import OptimBackend, ObjectiveResult
from cellgen.schedulers.density_lsm_scheduler import (
	DensityLSMScheduler,
	SchedulerDecision,
	SchedulerStage,
)

"""
Problems controls Drivers

Drivers provide interface only 
"""
@dataclass
class DensityLSMDriverConfig:
	hj_dt: float = 0.1
	force_switch_threshold: float = 0.90
	oia_tolerance: float = 0.015
	consecutive_cv_excess_limit: int = 2


class DensityLSMDriver:
	"""Three-stage driver coordinating density bridge and velocity updates."""

	def __init__(
		self,
		*,
		problem: DensityLSMProblemProtocol,
		config: DensityLSMDriverConfig | None = None,
		phi_init: fem.Function | None = None,
		rho_init: fem.Function | None = None,
		on_epoch: Callable[[int, fem.Function, fem.Function | None, float], None] | None = None,
	) -> None:
		self.problem = problem
		self.backend = backend
		self.scheduler = scheduler
		self.config = config or DensityLSMDriverConfig()

		self.phi: fem.Function | None = phi_init or getattr(self.problem, "phi", None)
		self.rho: fem.Function | None = rho_init
		self._lsm_active: bool = False
		self._s3_plateau_count: int = 0
		self._s3_committed: bool = False
		self.forced_switch_warning: bool = False
		self._beta: float = self.scheduler.config.beta_init
		self._consecutive_cv_excess: int = 0
		self._beta_pause_until: int = -1
		self._last_tai: float | None = None
		self._prev_interface_area: float | None = None
		self._last_J: float | None = None
		self._stage2_initialized: bool = False
		self._last_objective: ObjectiveResult | None = None
		self.on_epoch = on_epoch

	def run(self, max_iterations: Optional[int] = None) -> None:
		"""Execute the staged optimization loop."""
		max_iters = max_iterations or self.scheduler.config.max_iterations
		prev_stage: SchedulerStage | None = None
		if self.phi is None:
			raise RuntimeError("Initial level-set field (phi) must be provided to the driver.")

		while self.scheduler.iteration < max_iters:
			stage = self.scheduler.stage
			if stage != prev_stage:
				self._handle_stage_entry(stage)
				prev_stage = stage

			self._apply_beta_schedule(stage)
			self._maybe_set_beta()

			if stage == SchedulerStage.HEURISTIC:
				objective_val = self._run_heuristic_epoch()
			elif stage == SchedulerStage.LEVEL_SET:
				objective_val = self._run_stage3_epoch()
			else:
				objective_val = self._run_density_epoch()

			decision = self.scheduler.step(objective_val)
			self._handle_post_decision(decision)
			if self.on_epoch is not None:
				self.on_epoch(self.scheduler.iteration, self.phi, self.rho, objective_val)

	# --------------------------- stage handlers ---------------------------
	def _handle_stage_entry(self, stage: SchedulerStage) -> None:
		if stage == SchedulerStage.DENSITY:
			self._lsm_active = False
			self._beta = self.scheduler.config.beta_init
		elif stage == SchedulerStage.HEURISTIC:
			self._lsm_active = False
			self._s3_committed = False
			if not self._stage2_initialized:
				self._initial_stage2_comparison()
				self._stage2_initialized = True
		elif stage == SchedulerStage.LEVEL_SET:
			self._lsm_active = False
			self._s3_plateau_count = 0
			self._s3_committed = False

	# --------------------------- epoch runners ---------------------------
	def _run_density_epoch(self) -> float:
		"""Run one epoch of the density-bridge path (backend dependent)."""
		self._ensure_cast()
		objective_val, shape_sens = self._evaluate_density_path()

		if self.scheduler.should_reinitialize():
			if self.backend.backend_type == "density" and self.rho is not None:
				caster = getattr(self.backend, "backward_cast", None)
				if callable(caster):
					self.phi = caster(self.rho)
				else:
					self.phi = self.problem.backward_cast(self.rho)
			self._update_tai()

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
	def _evaluate_density_path(self) -> tuple[float, Optional[np.ndarray]]:
		"""Compute objective/gradient via density bridge and apply backend update."""
		forward_rho = self.rho or self.problem.forward_cast(self.phi)
		rho_filtered_arr, J, dJ_drho, shape_sens = self.problem.optim_target(forward_rho)

		rho_filtered_fn = fem.Function(self.problem.V0)
		rho_filtered_fn.x.array[:] = rho_filtered_arr
		rho_filtered_fn.x.scatter_forward()

		objective = ObjectiveResult(objective=J, gradient=dJ_drho)
		self.rho = self.backend.update(
			design_field=rho_filtered_fn,
			objective=objective,
		)
		self._last_objective = objective
		objective_val = self._reduce_objective(objective)
		self._last_J = objective_val
		self._prev_interface_area = self._prev_interface_area or self.problem._compute_interface_measure(
			self.rho,
			threshold=self.problem.config.vol_frac,
		)
		return objective_val, shape_sens

	def _run_lsm_epoch(self) -> float:
		"""Run one epoch of pure level-set velocity update."""
		self._ensure_cast()
		shape_sens = getattr(self, "_last_shape_sensitivity", None)
		if shape_sens is None and self.rho is not None:
			_, _, _, shape_sens = self.problem.optim_target(self.rho)

		if shape_sens is None:
			raise RuntimeError("Shape sensitivity is required for LSM update.")

		V_n = self.problem.compute_velocity_from_shape(
			phi=self.phi,
			shape_sensitivity=shape_sens,
		)
		self.phi = update_level_set(self.phi, V_n, dt=self.config.hj_dt)

		self.rho = self.problem.forward_cast(self.phi)
		rho_filtered_arr, J, dJ_drho, shape_sens = self.problem.optim_target(self.rho)
		objective = ObjectiveResult(objective=J, gradient=dJ_drho)
		self._last_objective = objective
		self._last_shape_sensitivity = shape_sens

		if self.scheduler.should_reinitialize():
			self._update_tai()

		objective_val = self._reduce_objective(objective)
		self._last_J = objective_val
		return objective_val

	# --------------------------- comparisons and switching ---------------------------
	def _initial_stage2_comparison(self) -> None:
		"""Single comparison before entering stage 2 to set initial active path."""
		density_delta = self._project_density_delta()
		lsm_delta = self._project_lsm_delta()

		score = oia(density_delta, lsm_delta)
		self._lsm_active = score < -self.config.oia_tolerance
		self._update_tai()

	def _handle_post_decision(self, decision: SchedulerDecision) -> None:
		# Stage 2 plateau-driven comparison
		if decision.should_compare_gradients:
			other_delta = self._project_lsm_delta() if not self._lsm_active else self._project_density_delta()
			active_delta = self._last_J - (self._last_J or 0.0)
			score = oia(active_delta, other_delta)
			if abs(score) > self.config.oia_tolerance:
				self._lsm_active = not self._lsm_active
			self._update_tai()

		# Stage 3 commit logic
		if decision.stage == SchedulerStage.LEVEL_SET and not self._s3_committed:
			self._check_stage3_switch(decision)

		# CV-based rollback handling
		if decision.plateau and decision.objective_cv is not None:
			if decision.objective_cv > self.scheduler.config.plateau_cv_threshold:
				self._consecutive_cv_excess += 1
				if self._consecutive_cv_excess >= self.config.consecutive_cv_excess_limit:
					self._beta *= self.scheduler.config.beta_rollback_factor
					self._beta_pause_until = self.scheduler.iteration + self.scheduler.config.min_plateau_interval
					self._consecutive_cv_excess = 0
			else:
				self._consecutive_cv_excess = 0

	def _check_stage3_switch(self, decision: SchedulerDecision) -> None:
		cfg = self.config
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
			self._update_tai()
			self._commit_lsm()

	def _commit_lsm(self) -> None:
		self._lsm_active = True
		self._s3_committed = True
		self._beta = min(self._beta, self.scheduler.config.beta_max)
		self._maybe_set_beta()

	# --------------------------- helpers ---------------------------
	def _apply_beta_schedule(self, stage: SchedulerStage) -> None:
		if self._beta_pause_until >= 0 and self.scheduler.iteration < self._beta_pause_until:
			return

		if stage == SchedulerStage.DENSITY:
			self._beta = self.scheduler.config.beta_init
		elif stage == SchedulerStage.HEURISTIC:
			self._beta = min(
				self._beta + self.scheduler.config.delta_beta_slow,
				self.scheduler.config.beta_max,
			)
		elif stage == SchedulerStage.LEVEL_SET:
			if not self._s3_committed:
				self._beta = min(
					self._beta + self.scheduler.config.delta_beta_fast,
					self.scheduler.config.beta_max,
				)

	def _maybe_set_beta(self) -> None:
		"""Set beta on backend when the backend exposes the method."""
		setter = getattr(self.backend, "set_beta", None)
		if callable(setter):
			setter(self._beta)

	def _ensure_cast(self) -> None:
		if self.rho is None:
			self.rho = self.problem.forward_cast(self.phi)

	def _update_tai(self) -> None:
		rho_src = self.rho or self.problem.forward_cast(self.phi)
		interface_area = self.problem._compute_interface_measure(
			rho_src,
			threshold=self.problem.config.vol_frac,
		)
		self._last_tai = topology_activity_index(interface_area, self._prev_interface_area)
		self._prev_interface_area = interface_area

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
		self._ensure_cast()
		rho_clone = self._clone_function(self.rho)
		rho_filtered_arr, J, dJ_drho, _ = self.problem.optim_target(rho_clone)
		objective_before = float(np.sum(J))

		rho_filtered_fn = fem.Function(self.problem.V0)
		rho_filtered_fn.x.array[:] = rho_filtered_arr
		rho_filtered_fn.x.scatter_forward()

		objective = ObjectiveResult(objective=J, gradient=dJ_drho)
		rho_new = self.backend.update(
			design_field=rho_filtered_fn,
			objective=objective,
		)
		_, J_after, _, _ = self.problem.optim_target(rho_new)
		objective_after = float(np.sum(J_after))
		return objective_after - objective_before

	def _project_lsm_delta(self) -> float:
		"""Simulate one velocity-driven step (no state mutation)."""
		self._ensure_cast()
		shape_sens = getattr(self, "_last_shape_sensitivity", None)
		if shape_sens is None and self.rho is not None:
			_, _, _, shape_sens = self.problem.optim_target(self.rho)
		if shape_sens is None:
			return 0.0

		phi_clone = self._clone_function(self.phi)
		V_n = self.problem.compute_velocity_from_shape(phi_clone, shape_sensitivity=shape_sens)
		phi_new = update_level_set(phi_clone, V_n, dt=self.config.hj_dt)
		rho_new = self.problem.forward_cast(phi_new)
		_, J_after, _, _ = self.problem.optim_target(rho_new)
		objective_after = float(np.sum(J_after))

		# baseline
		rho_curr = self.rho or self.problem.forward_cast(self.phi)
		_, J_before, _, _ = self.problem.optim_target(rho_curr)
		objective_before = float(np.sum(J_before))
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
