import numpy as np
import ufl
from dolfinx import fem
from typing import Literal, Any, Callable
from dataclasses import dataclass

from cellgen import MaterialProperty
from cellgen.sdf import normalize_levelset
from cellgen.filters import ThresholdProjectionFilter
from cellgen.optim.oc import optimization_criteria
from cellgen.protocols.optim_backends import (
	DensityBackend,
	ForwardCastResult,
	ObjectiveResult,
)
from cellgen.top.lsm_density import level_set_to_density, density_to_level_set


@dataclass
class OCBackendConfig:
	vol_frac: float
	penalty: float = 3.0
	rho_min: float = 1e-3
	rho_max: float = 1.0 - 1e-3
	beta: float = 10.0
	norm_factor: float = 5.0

	@classmethod
	def from_problem_config(
		cls,
		cfg: Any,
		beta: float | None = None,
		norm_factor: float | None = None,
	):
		return cls(
			vol_frac=cfg.vol_frac,
			penalty=cfg.penalty,
			rho_min=cfg.rho_min,
			rho_max=cfg.rho_max,
			beta=beta if beta is not None else 10.0,
			norm_factor=norm_factor if norm_factor is not None else 5.0,
		)

	def build_backend(
		self,
		*,
		mat: MaterialProperty,
		V_rho: fem.FunctionSpace,
		V_phi: fem.FunctionSpace,
		h_min: float,
		compute_displacement,
		proj_filter: ThresholdProjectionFilter | None,
		elem_vols: np.ndarray,
		objective_callback: Callable[[fem.Function], Any] | None = None,
	) -> "OCBackend":
		backend = OCBackend(
			mat=mat,
			V_rho=V_rho,
			V_phi=V_phi,
			h_min=h_min,
			vol_frac=self.vol_frac,
			compute_displacement=compute_displacement,
			penalty=self.penalty,
			rho_min=self.rho_min,
			rho_max=self.rho_max,
			beta=self.beta,
			proj_filter=proj_filter,
			elem_vols=elem_vols,
			norm_factor=self.norm_factor,
			objective_callback=objective_callback,
		)
		return backend


class OCBackend(DensityBackend):
	"""Density-based backend using Optimality Criteria update."""

	backend_type: Literal["density"] = "density"

	def __init__(
		self,
		mat: MaterialProperty,
		V_rho: fem.FunctionSpace,
		V_phi: fem.FunctionSpace,
		h_min: float,
		vol_frac: float,
		compute_displacement,
		penalty: float = 3.0,
		rho_min: float = 1e-3,
		rho_max: float = 1.0 - 1e-3,
		beta: float = 10.0,
		proj_filter: ThresholdProjectionFilter | None = None,
		elem_vols: np.ndarray | None = None,
		norm_factor: float = 5.0,
		objective_callback: Callable[[fem.Function], Any] | None = None,
	):
		self.mat = mat
		self.V_rho = V_rho
		self.V_phi = V_phi
		self.h_min = h_min
		self.vol_frac = vol_frac
		self.penalty = penalty
		self.rho_min = rho_min
		self.rho_max = rho_max
		self.beta = beta
		self.compute_displacement = compute_displacement
		self.proj_filter = proj_filter
		self.elem_vols = elem_vols
		self.norm_factor = norm_factor
		self.objective_callback = objective_callback
		self._last_design_field_for_update: fem.Function | None = None

	def forward_cast(self, phi: fem.Function) -> ForwardCastResult:
		rho, drho_dphi, meta = level_set_to_density(
			phi,
			V_rho=self.V_rho,
			vol_frac=self.vol_frac,
			rho_min=self.rho_min,
			rho_max=self.rho_max,
			beta=self.beta,
		)
		return ForwardCastResult(field=rho, sensitivity=drho_dphi, meta=meta)

	def backward_cast(self, rho: fem.Function) -> fem.Function:
		phi = density_to_level_set(
			rho,
			V_phi=self.V_phi,
			vol_frac=self.vol_frac,
			beta=self.beta,
		)
		phi_norm = normalize_levelset(
			phi,
			h_min=self.h_min,
			factor=self.norm_factor,
		)
		return phi_norm

	def set_beta(self, beta: float) -> None:
		self.beta = beta

	def compute_objective(self, rho: fem.Function) -> ObjectiveResult:
		if self.objective_callback is None:
			raise ValueError("objective_callback must be provided for OC backend compute_objective.")

		result = self.objective_callback(rho)
		if isinstance(result, tuple) and len(result) == 2:
			work_field, obj_res = result
			self._last_design_field_for_update = work_field
			return obj_res
		elif isinstance(result, ObjectiveResult):
			self._last_design_field_for_update = None
			return result
		else:
			raise TypeError("objective_callback must return ObjectiveResult or (design_field, ObjectiveResult)")

	def update(self, design_field: fem.Function, objective: ObjectiveResult) -> fem.Function:
		if self.elem_vols is None:
			raise ValueError("Element volumes (elem_vols) must be provided for OC update.")

		rho_work = self._last_design_field_for_update or design_field
		rho_arr = rho_work.x.array
		rho_new_arr, _ = optimization_criteria(
			rho=rho_arr,
			dc_drho=objective.gradient,
			elem_vols=self.elem_vols,
			vol_frac=self.vol_frac,
			rho_min=self.rho_min,
			rho_max=self.rho_max,
			method="asymptotic",
		)
		design_field.x.array[:] = rho_new_arr
		design_field.x.scatter_forward()
		self._last_design_field_for_update = None
		return design_field

	def compute_velocity(self, phi: fem.Function, objective: ObjectiveResult) -> fem.Function:
		raise NotImplementedError("Level-set speed computation is not implemented for OC backend.")

