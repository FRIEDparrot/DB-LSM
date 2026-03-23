from __future__ import annotations

import numpy as np
from typing import Literal, Any
from dataclasses import dataclass

from cellgen.optim.oc import optimization_criteria
from cellgen.optim.optim_backends import DensityTypeBackend, ObjectiveResult


@dataclass
class OCBackendConfig:
    vol_frac: float
    penalty: float = 3.0
    rho_min: float = 1e-3
    rho_max: float = 1.0 - 1e-3
    oc_method: Literal["asymptotic", "bisection"] = "asymptotic"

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
            oc_method=getattr(cfg, "oc_method", "asymptotic"),
        )

class OCBackend(DensityTypeBackend):
    """
    Density-based backend using Optimality Criteria update.
    """
    backend_type = "density"
    solver_type = "ndarray"

    def __init__(
            self,
            cfg: OCBackendConfig,
            elem_vols: np.ndarray,
    ):
        self.cfg = cfg
        self.elem_vols = elem_vols

    def update(
            self,
            design_field: np.ndarray,
            objective: ObjectiveResult,
            **_: Any,
    ) -> np.ndarray:
        """
        Perform one OC update using provided filtered field and gradient.

        :param design_field:
        :param objective:
        :return:
        """
        rho_new_arr, _ = optimization_criteria(
            rho=design_field,
            dc_drho=objective.gradient,
            elem_vols=self.elem_vols,
            vol_frac=self.cfg.vol_frac,
            rho_min=self.cfg.rho_min,
            rho_max=self.cfg.rho_max,
            method=self.cfg.oc_method,
        )
        return rho_new_arr
