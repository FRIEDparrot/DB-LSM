from __future__ import annotations

import numpy as np
from typing import Literal, Any, Union
from dataclasses import dataclass

from dolfinx import fem

from cellgen.optim.oc import optimization_criteria
from cellgen.backend.optim_backends import DensityTypeBackend, ObjectiveResult
from cellgen.top import rho_from_phi, phi_from_rho

"""
The design mask application should also be covered in backend part.
"""

@dataclass
class OCBackendConfig:
    vol_frac: float
    penalty: float = 3.0
    oc_method: Literal["bisection"] = "bisection"
    rho_min: float = 1e-3
    rho_max: float = 1.0 - 1e-3
    zeta: float = 0.2   # zeta (float): Move limit for density update.

    @classmethod
    def from_problem_config(
            cls,
            cfg: Any,
    ) -> OCBackendConfig:
        return cls(
            vol_frac=cfg.vol_frac,
            penalty=cfg.penalty,
            oc_method=getattr(cfg, "oc_method", "bisection"),
            rho_min=getattr(cfg, "rho_min", 1e-3),
            rho_max=getattr(cfg, "rho_max", 1.0 - 1e-3),
            zeta=getattr(cfg, "zeta", 0.2),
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
        self.config = cfg
        self.elem_vols = elem_vols
        self.total_volume = float(np.sum(elem_vols))

    def update(
            self,
            design_field: np.ndarray,
            objective: ObjectiveResult,
            **_: Any,
    ) -> np.ndarray:
        r"""
        Perform one OC update using provided filtered field and gradient.

        .. math::
            \rho_{K+1} = \begin{cases}
            \max \left\{ (1 - \zeta) \rho_{K}, \rho_{\min} \right\}  &  \text{if} \quad \rho_{K} B_{K}^{n} \leq  \max\left\{ (1- \zeta) \rho_{K}, \rho_{\min} \right\} \\
            \min \left\{ (1 + \zeta ) \rho_{K}, 1\right\}  &  \text{if} \quad \rho_{K} B _{K}^{n} \geq  \min\left\{ (1 + \zeta) \rho_{K}, 1\right\}   \\
            \rho_{K} B_{K}^{\eta}  &  \text{otherwise}
            \end{cases}

        :param design_field:
        :param objective:
        :return:
        """
        cfg = self.config
        rho_array = design_field
        dc_array  = objective.gradient
        zeta = cfg.zeta
        lower = np.maximum(cfg.rho_min, rho_array * (1 - zeta))
        upper = np.minimum(cfg.rho_max, rho_array * (1 + zeta))
        lower_volume = np.sum(lower * self.elem_vols) / self.total_volume
        upper_volume = np.sum(upper * self.elem_vols) / self.total_volume
        if not lower_volume <= cfg.vol_frac <= upper_volume:
            # The target is outside the configured one-step move limits. Use
            # the physical bounds for this update so the volume constraint can
            # be reached; subsequent updates use the configured move limit.
            zeta = 1.0
        Lmbda = optimization_criteria(
            rho=rho_array,
            dc_drho=dc_array,
            elem_vols=self.elem_vols,
            vol_frac=cfg.vol_frac,
            rho_min=cfg.rho_min,
            rho_max=cfg.rho_max,
            method=cfg.oc_method,
            zeta=zeta,
        )
        B_k = np.maximum(-dc_array / (Lmbda * self.elem_vols), 1e-10)
        lower = np.maximum(cfg.rho_min, rho_array * (1 - zeta))
        upper = np.minimum(cfg.rho_max, rho_array * (1 + zeta))

        # Create result array and fill non-design region with max density
        rho_sol_array = np.clip(rho_array * np.sqrt(B_k), lower, upper)
        current_volume = np.sum(rho_sol_array * self.elem_vols) / self.total_volume
        if np.abs(current_volume - cfg.vol_frac) > 0.01:
            raise ValueError(
                f"OC update could not satisfy the volume constraint: "
                f"current={current_volume:.4f}, target={cfg.vol_frac:.4f}"
            )
        return rho_sol_array
