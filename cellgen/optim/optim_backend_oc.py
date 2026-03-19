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
		proj_filter: ThresholdProjectionFilter | None,
		elem_vols: np.ndarray,
		objective_callback: Callable[[fem.Function], Any] | None = None,
	) -> "OCBackend":
		backend = OCBackend(
			cfg=self,
			mat=mat,
			V_rho=V_rho,
			V_phi=V_phi,
			h_min=h_min,
			proj_filter=proj_filter,
			elem_vols=elem_vols,
			objective_callback=objective_callback,
		)
		return backend


class OCBackend(DensityBackend):
	"""Density-based backend using Optimality Criteria update."""

	backend_type: Literal["density"] = "density"

	def __init__(
		self,
		cfg: OCBackendConfig,
		mat: MaterialProperty,
		V_rho: fem.FunctionSpace,
		V_phi: fem.FunctionSpace,
		h_min: float,
		elem_vols: np.ndarray | None = None,
		objective_callback: Callable[[fem.Function], ObjectiveResult] | None = None,
	):
		self.cfg = cfg
		self.mat = mat
		self.V_rho = V_rho
		self.V_phi = V_phi
		self.h_min = h_min
		self.elem_vols = elem_vols
		self.objective_callback = objective_callback

	def forward_cast(self, phi: fem.Function) -> ForwardCastResult:
		rho, drho_dphi, meta = level_set_to_density(
			phi,
			V_rho=self.V_rho,
			vol_frac=self.cfg.vol_frac,
			rho_min=self.cfg.rho_min,
			rho_max=self.cfg.rho_max,
			beta=self.cfg.beta,
		)
		return ForwardCastResult(field=rho, sensitivity=drho_dphi, meta=meta)

	def backward_cast(self, rho: fem.Function) -> fem.Function:
		phi = density_to_level_set(
			rho,
			V_phi=self.V_phi,
			vol_frac=self.cfg.vol_frac,
			beta=self.cfg.beta,
		)
		phi_norm = normalize_levelset(
			phi,
			h_min=self.h_min,
			factor=self.cfg.norm_factor,
		)
		return phi_norm

	def set_beta(self, beta: float) -> None:
		self.cfg.beta = beta

	def compute_objective(self, rho: fem.Function) -> ObjectiveResult:
		if self.objective_callback is None:
			raise ValueError("objective_callback must be provided for OC backend compute_objective.")

		result = self.objective_callback(rho)
		if isinstance(result, ObjectiveResult):
			return result
		raise TypeError("objective_callback must return ObjectiveResult")

	def update(
		self,
		rho_filtered: fem.Function,
		design_field: fem.Function | None = None,
		objective: ObjectiveResult | None = None,
	) -> tuple[fem.Function, ObjectiveResult]:
		if self.elem_vols is None:
			raise ValueError("Element volumes (elem_vols) must be provided for OC update.")

		rho_work = rho_filtered
		objective = objective or self.compute_objective(rho_work)
		rho_arr = rho_work.x.array
		rho_new_arr, _ = optimization_criteria(
			rho=rho_arr,
			dc_drho=objective.gradient,
			elem_vols=self.elem_vols,
			vol_frac=self.cfg.vol_frac,
			rho_min=self.cfg.rho_min,
			rho_max=self.cfg.rho_max,
			method="asymptotic",
		)
		target = design_field or fem.Function(self.V_rho)
		target.x.array[:] = rho_new_arr
		target.x.scatter_forward()
		return target, objective

	def compute_velocity(self, phi: fem.Function, objective: ObjectiveResult) -> fem.Function:
		pass

