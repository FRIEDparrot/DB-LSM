from typing import Any

import numpy as np
from cellgen.backend import ObjectiveResult
from cellgen.backend.optim_backends import (
    DensityTypeBackend,
    DensityBridgedTypeBackend
)
from cellgen.top.lsm_density import rho_from_phi
from cellgen.optim import MMASolver, MMAConfig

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
    res = (np.sum(rho * elem_vols) / np.sum(elem_vols) - vol_frac)  # scale this constraint to make it more effective
    return res, elem_vols


class MMADensityBackend(DensityTypeBackend):
    backend_type = "density"

    def __init__(
            self,
            elem_vols: np.ndarray,
            vf: float = 0.4,
            cfg: MMAConfig | None = None,
    ):
        super().__init__()
        mma_cfg = cfg if cfg is not None else MMAConfig()
        self.mma_problem = MMASolver(
            low_bnd=np.ones_like(elem_vols) * 1e-3,
            up_bnd=np.ones_like(elem_vols),
            config=mma_cfg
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


def vol_constraint_phi(phi: np.ndarray,
                       nodal_vols: np.ndarray,
                       total_volume: float,
                       vol_frac: float,
                       alpha: float,
                       beta: float) -> tuple[float, np.ndarray]:
    r"""
    V/V_total < vol_frac

    .. math::
        \frac{dc}{d\phi_e} = \frac{v_{e}}{V_D}\frac{\partial \mathcal{H}}{\partial \phi_e}
        \left[1 - \frac{v_e\,\dfrac{\mathcal{H}_e^2}{\alpha^2}(1-e^{-\beta\phi_e})}
        {\displaystyle\sum_k v_k \frac{\mathcal{H}_k^2}{\alpha^2}(1-e^{-\beta\phi_k})}\right]

    The second term is small so we can neglect it.

    Note for the stability, we will still use the boundary coefficient :math:`\mathcal{B}` to
        substitute the derivative for stability,
    :param phi: phi (cg1 array value)
    :param nodal_vols: nodal volume for each node.
    :param vol_frac:
    :param total_volume
    :param alpha:
    :param beta:
    :return:
    """
    # here alpha always use 1.0, use the solid fraction as the volume constraint 
    rho = rho_from_phi(phi, alpha=alpha, V_f=vol_frac, beta=beta)
    g = np.dot(rho, nodal_vols) / total_volume - vol_frac
    dg_dh = nodal_vols / total_volume    # compute partial g / partial phi using chain rule
    exp_arg = np.exp(np.clip(-beta * phi, -50.0, 50.0))
    boundary_coef = 4 * exp_arg / (1 + exp_arg) ** 2
    # nom = rho**2/alpha**2 * (1 - exp_arg)
    # corr_coef = 1 - (nodal_vols * nom)/np.dot(nodal_vols, nom)
    dg_dphi = dg_dh * boundary_coef # * corr_coef
    return g, dg_dphi


class MMABridgedBackend(DensityBridgedTypeBackend):
    backend_type = "density_bridged"
    solver_type = "ndarray"

    def __init__(
            self,
            vols: np.ndarray,
            vf: float,
            cfg: MMAConfig | None = None,
    ):
        """Level-Set Based backend using MMA.
        Only used for density-bridged LevelSet method
            (since the constraint for LSM directly embedded in velocity function.)
        - For density bridged LSM is defined by the density field,

        :param vols: used for compute the total volume of Volume Constraint,
        :param vf: volume fraction
        :param cfg: optional MMA solver configuration
        """
        super().__init__()
        mma_cfg = cfg if cfg is not None else MMAConfig()
        # for the normalized level-set, the design variable is in the range of [-1, 1]
        self.alpha = None
        self.beta = None
        # compute nodal volumes for volume constraint, using lumped mass matrix approach
        self.mma_solver = MMASolver(
            low_bnd=np.ones_like(vols) * -1.0,
            up_bnd=np.ones_like(vols),
            config=mma_cfg,
        )
        total_volume = np.sum(vols)
        self.mma_solver.add_constraint(
            f=lambda x: vol_constraint_phi(
                x, nodal_vols=vols,
                vol_frac=vf, total_volume=total_volume,
                alpha=self.alpha, beta=self.beta,
            ),
            df_dx=True,
        )

    def update(
            self,
            design_field: np.ndarray,
            objective: ObjectiveResult,
            *,
            dc_drho: np.ndarray,
            alpha: float,
            beta: float,
            **kwargs: Any,
    ) -> np.ndarray:
        self.alpha = alpha
        self.beta = beta
        phi_array = design_field
        dJ_dphi_array = objective.gradient
        phi_new = self.mma_solver.step(
            x0=phi_array, f0=objective.value, df0_dx=dJ_dphi_array,
            x_min=None, x_max=None,
        )
        return phi_new
