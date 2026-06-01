from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from dolfinx import fem

from cellgen.backend.optim_backends import LevelSetTypeBackend, ObjectiveResult
from cellgen.optim import monotone_bisection_search_phi
from cellgen.utils import nodal_volumes


@dataclass
class ODELSMBackendConfig:
    vol_frac: float
    dt: float = 0.01
    lagrange_lower: float = -1.0e6
    lagrange_upper: float = 1.0e6
    volume_tolerance: float = 1.0e-3
    max_bisection_iter: int = 100
    lagrange_tolerance: float = 1.0e-12

    @classmethod
    def from_problem_config(
        cls,
        cfg: Any,
    ) -> "ODELSMBackendConfig":
        return cls(
            vol_frac=cfg.vol_frac,
            dt=getattr(cfg, "odelsm_dt", 0.01),
            lagrange_lower=getattr(cfg, "odelsm_lagrange_lower", -1.0e3),
            lagrange_upper=getattr(cfg, "odelsm_lagrange_upper", 1.0e3),
            volume_tolerance=getattr(cfg, "odelsm_volume_tolerance", 1.0e-3),
            max_bisection_iter=getattr(cfg, "odelsm_max_bisection_iter", 100),
            lagrange_tolerance=getattr(cfg, "odelsm_lagrange_tolerance", 1.0e-12),
        )


class ODELSMBackend(LevelSetTypeBackend):
    r"""
    ODE-driven level-set backend using a scalar Lagrange multiplier bisection.

    .. math::
        \phi_{k+1} = \phi_{k} + \Delta t (\beta - \lambda)
    """

    backend_type = "level_set"
    solver_type = "Function"

    def __init__(
            self,
            cfg: ODELSMBackendConfig,
            V1: fem.FunctionSpace,
            nodal_mask: np.ndarray | None = None,
    ):
        self.config = cfg
        self.V_phi = V1
        coords = V1.tabulate_dof_coordinates()
        self.nodal_mask = (
            nodal_mask.astype(bool, copy=True)
            if nodal_mask is not None
            else np.ones(len(coords), dtype=bool)
        )
        self.nodal_vols = nodal_volumes(V1.mesh)
        self.design_volume = float(np.sum(self.nodal_vols[self.nodal_mask]))
        if self.design_volume <= 0.0:
            raise ValueError("Design nodal volume must be positive for ODE-LSM update.")
        self.last_lambda: float | None = None
        self.last_volume_fraction: float | None = None

    def update(
            self,
            design_field: fem.Function,
            objective: ObjectiveResult,
            *,
            target_volume_fraction: float | None = None,
            **_: Any,
    ) -> fem.Function:
        cfg = self.config
        phi = design_field
        beta = objective.gradient   #  beta used to update the level-set
        if not isinstance(beta, fem.Function):
            raise TypeError("ODELSM Backend expects the objective gradient to be a fem.Function.")

        phi_arr = phi.x.array
        beta_arr = beta.x.array
        target = cfg.vol_frac if target_volume_fraction is None else target_volume_fraction

        Lmbda, vol_frac, phi_arr = monotone_bisection_search_phi(
            beta_arr = beta_arr,
            phi_arr = phi_arr,
            nodal_vols=self.nodal_vols,
            nodal_mask=self.nodal_mask,
            target=target,
            lower=cfg.lagrange_lower,
            upper=cfg.lagrange_upper,
            relative_tol=cfg.volume_tolerance,
            x_tol=cfg.lagrange_tolerance,
            max_iter=cfg.max_bisection_iter,
            dt=cfg.dt,
        )
        phi_new = fem.Function(self.V_phi)
        phi_new.x.array[:] = phi_arr
        phi_new.x.scatter_forward()

        self.last_lambda = float(Lmbda)
        self.last_volume_fraction = float(vol_frac)
        return phi_new
