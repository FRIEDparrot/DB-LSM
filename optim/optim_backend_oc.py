from __future__ import annotations

import numpy as np
from dolfinx import fem
from typing import Literal, Any
from dataclasses import dataclass

from cellgen import MaterialProperty
from cellgen.optim.oc import optimization_criteria
from cellgen.optim.optim_backends import OptimBackend, ObjectiveResult


@dataclass
class OCBackendConfig:
	vol_frac: float
	penalty: float = 3.0
	rho_min: float = 1e-3
	rho_max: float = 1.0 - 1e-3
	method: Literal["asymptotic", "bisection"] = "asymptotic"

	@classmethod
	def from_problem_config(
		cls,
		cfg: Any,
	) -> OCBackendConfig:
		return cls(
			vol_frac=cfg.vol_frac,
			penalty=cfg.penalty,
			rho_min=cfg.rho_min,
			rho_max=cfg.rho_max,
			method=getattr(cfg, "oc_method", "asymptotic"),
		)

	def build_backend(
		self,
		*,
		mat: MaterialProperty,
		V_rho: fem.FunctionSpace,
		elem_vols: np.ndarray,
	) -> OCBackend:
		backend = OCBackend(
			cfg=self,
			mat=mat,
			V0=V_rho,
			elem_vols=elem_vols,
		)
		return backend


class OCBackend(OptimBackend):
	"""
	Density-based backend using Optimality Criteria update.
	"""
	backend_type: Literal["density"] = "density"

	def __init__(
		self,
		cfg: OCBackendConfig,
		mat: MaterialProperty,
		V0: fem.FunctionSpace,
		elem_vols: np.ndarray | None = None,
	):
		self.cfg = cfg
		self.mat = mat
		self.V_rho = V0
		self.elem_vols = elem_vols

	def update(
		self,
		design_field: fem.Function,
		objective: ObjectiveResult,
		**_: Any,
	) -> fem.Function:
		"""
		Perform one OC update using provided filtered field and gradient.

		:param design_field:
		:param objective:
		:return:
		"""
		if self.elem_vols is None:
			raise ValueError("Element volumes (elem_vols) must be provided for OC update.")

		rho_work = design_field
		rho_arr = rho_work.x.array
		rho_new_arr, _ = optimization_criteria(
			rho=rho_arr,
			dc_drho=objective.gradient,
			elem_vols=self.elem_vols,
			vol_frac=self.cfg.vol_frac,
			rho_min=self.cfg.rho_min,
			rho_max=self.cfg.rho_max,
			method=self.cfg.method,
		)
		target = fem.Function(self.V_rho)
		target.x.array[:] = rho_new_arr
		target.x.scatter_forward()
		return target


