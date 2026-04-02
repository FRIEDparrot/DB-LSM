from typing import Union, Any

import numpy as np
from dolfinx import fem

from cellgen.backend import ObjectiveResult
from cellgen.backend.optim_backends import (
    DensityTypeBackend,
    DensityBridgedTypeBackend
)
from cellgen.top import rho_from_phi
from cellgen.optim import MMASolver, MMABackendConfig

"""
Topology Optimization Using MMA backend
"""


def vol_constraint_rho(rho, elem_vols, vol_frac):
    """
    V/V_total < vol_frac
    :param rho:
    :param elem_vols:
    :param vol_frac:
    :return:
    """
    res = (np.sum(rho * elem_vols) / np.sum(elem_vols) - vol_frac)   # scale this constraint to make it more effective
    return res, elem_vols

class MMADensityBackend(DensityTypeBackend):
    backend_type = "density"
    def __init__(self, elem_vols: np.ndarray, vf: float =0.4):
        super().__init__()
        cfg = MMABackendConfig()
        self.mma_problem = MMASolver(
            low_bnd=np.ones_like(elem_vols) * 1e-3,
            up_bnd=np.ones_like(elem_vols),
            config=cfg
        )
        self.mma_problem.add_constraint(
            f=lambda x: vol_constraint_rho(x, elem_vols=elem_vols, vol_frac=vf),
            df_dx=True,
        )

    def update(self,
               design_field: np.ndarray,
               objective: ObjectiveResult,
               **kwargs) -> np.ndarray:
        return self.mma_problem.step(
            x0=design_field, f0=objective.value, df0_dx=objective.gradient,
            x_min=None, x_max=None,
        )

def vol_constraint_phi(phi_dg0, vols, vol_frac, alpha, beta):
    """
    V/V_total < vol_frac
    :param phi_dg0: phi in dg0 space
    :param vols:
    :param vol_frac:
    :param alpha:
    :param beta:
    :return:
    """
    rho = rho_from_phi(phi_dg0, alpha=alpha,V_f=vol_frac, beta=beta, rho_min=1e-3, rho_max=1.0-1e-3)
    res = (np.sum(rho * vols) / np.sum(vols) - vol_frac)   # scale this constraint to make it more effective
    return res, vols


class MMABridgedBackend(DensityBridgedTypeBackend):
    backend_type = "level_set"
    solver_type = "Function"
    def __init__(self,
                 elem_vols: np.ndarray,
                 vf: float =0.4):
        """Level-Set Based backend using MMA.
        Only used for density-bridged LevelSet method (
            since the constraint for LSM directly embedded in velocity function.
        )
        - For density bridged LSM is defined by the density field,

        :param elem_vols:
        :param vf: volume fraction
        """
        super().__init__()
        cfg = MMABackendConfig()
        # for the normalized level-set, the design variable is in the range of [-1, 1]
        self.mma_solver = MMASolver(
            low_bnd=np.ones_like(elem_vols) * (-1.0 + 1e-3),
            up_bnd=np.ones_like(elem_vols),
            config=cfg
        )
        self.mma_solver.add_constraint(
            f=lambda x: vol_constraint_rho(x, elem_vols=elem_vols, vol_frac=vf),
            df_dx=True,
        )

    def update(
        self,
        design_field: Union[np.ndarray|fem.Function],
        objective: ObjectiveResult,
        *,
        rho,
        drho_dphi: fem.Function,
        **kwargs: Any,
    ) -> fem.Function:
        pass
