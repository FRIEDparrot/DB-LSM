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
    oc_method: Literal["asymptotic", "bisection"] = "asymptotic"
    rho_min: float = 1e-3
    rho_max: float = 1.0 - 1e-3
    zeta: float = 0.2,   # zeta (float): Move limit for density update.

    @classmethod
    def from_problem_config(
            cls,
            cfg: Any,
    ) -> OCBackendConfig:
        return cls(
            vol_frac=cfg.vol_frac,
            penalty=cfg.penalty,
            oc_method=getattr(cfg, "oc_method", "asymptotic"),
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
            rho_min: float = 1e-3,
            rho_max: float = 1.0 - 1e-3,
            **_: Any,
    ) -> np.ndarray:
        """
        Perform one OC update using provided filtered field and gradient.

        .. math::
            \rho_{K+1} = \begin{cases}
            \max \left\{ (1 - \zeta) \rho_{K}, \rho_{\min} \right\}  &  \text{if} \quad \rho_{K} B_{K}^{n} \leq  \max\left\{ (1- \zeta) \rho_{K}, \rho_{\min} \right\} \\
            \min \left\{ (1 + \zeta ) \rho_{K}, 1\right\}  &  \text{if} \quad \rho_{K} B _{K}^{n} \geq  \min\left\{ (1 + \zeta) \rho_{K}, 1\right\}   \\
            \rho_{K} B_{K}^{\eta}  &  \text{otherwise}
            \end{cases}

        :param design_field:
        :param objective:
        :param rho_min:
        :param rho_max:
        :return:
        """
        cfg = self.config
        rho_array = design_field
        dc_array  = objective.gradient
        zeta = cfg.zeta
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
        # Optimized: avoid redundant array creation and computation
        B_k = np.maximum(-dc_array / Lmbda, 1e-10)
        lower = np.maximum(rho_min, rho_array * (1 - zeta))
        upper = np.minimum(rho_max, rho_array * (1 + zeta))

        # Create result array and fill non-design region with max density
        rho_sol_array = np.clip(rho_array * np.sqrt(B_k), lower, upper)
        current_volume = np.sum(rho_sol_array * self.elem_vols) / self.total_volume
        if np.abs(current_volume - cfg.vol_frac) > 0.05:
            print(
                f"Warning: Volume constraint not satisfied! "
                f"Current: {current_volume:.4f}, Target: {cfg.vol_frac:.4f}"
            )
        return rho_sol_array


# class OCBridgedBackend(DensityBridgedTypeBackend):
#     """
#     Perform OC on a density-bridged field
#
#     This might be the most natural way for mapping
#     """
#     def __init__(self, elem_vols: np.ndarray, config:OCBackendConfig):
#         self.config = config
#         self.elem_vols = elem_vols
#
#     def update(
#         self,
#         design_field: np.ndarray,
#         objective: ObjectiveResult,
#         *,
#         dc_drho: np.ndarray,
#         alpha: float,
#         beta: float,
#         **kwargs: Any,
#     ) -> np.ndarray:
#         cfg=self.config
#         rho = rho_from_phi(phi=design_field, alpha=alpha, beta=beta)
#         rho_new_arr, _ = optimization_criteria(
#             rho=rho,
#             dc_drho=dc_drho,
#             elem_vols=self.elem_vols,
#             vol_frac=self.config.vol_frac,
#             rho_min=cfg.rho_min,
#             rho_max=cfg.rho_max,
#             method=self.config.oc_method,
#             zeta=cfg.zeta,
#         )
#         phi_new_arr = phi_from_rho(
#             rho=rho_new_arr, V_f=cfg.vol_frac, alpha=alpha, beta=beta
#         )
#         return phi_new_arr