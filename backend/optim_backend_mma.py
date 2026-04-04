from typing import Any

import numpy as np
from dolfinx import fem
from dolfinx.fem.petsc import assemble_matrix
import ufl

from cellgen.backend import ObjectiveResult
from cellgen.backend.optim_backends import (
    DensityTypeBackend,
    DensityBridgedTypeBackend
)
from cellgen.top import rho_from_phi_drv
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

    def __init__(self, elem_vols: np.ndarray, vf: float = 0.4):
        super().__init__()
        cfg = MMAConfig()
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


def vol_constraint_phi(phi: np.ndarray,
                       nodal_vols: np.ndarray,
                       vol_frac: float,
                       total_volume: float,
                       alpha: float,
                       beta: float):
    """
    V/V_total < vol_frac
    :param phi: phi (cg1 array value)
    :param nodal_vols: nodal volume for each node.
    :param vol_frac:
    :param total_volume:
    :param alpha:
    :param beta:
    :return:
    """
    rho, drho_dphi = rho_from_phi_drv(phi, alpha=alpha, V_f=vol_frac, beta=beta)
    g = np.dot(rho, nodal_vols) / total_volume - vol_frac
    dg_dphi = drho_dphi * nodal_vols / total_volume
    return g, dg_dphi


class MMABridgedBackend(DensityBridgedTypeBackend):
    backend_type = "level_set"
    solver_type = "Function"

    def __init__(self, elem_vols: np.ndarray, V1: fem.FunctionSpace, vf: float = 0.4):
        """Level-Set Based backend using MMA.
        Only used for density-bridged LevelSet method
            (since the constraint for LSM directly embedded in velocity function.)
        - For density bridged LSM is defined by the density field,

        :param elem_vols: used for compute the total volume of Volume Constraint,
        :param vf: volume fraction
        """
        super().__init__()
        cfg = MMAConfig()
        total_volume = np.sum(elem_vols)
        # for the normalized level-set, the design variable is in the range of [-1, 1]
        self.alpha = None
        self.beta = None
        self.V1 = V1
        node_number = V1.dofmap.index_map.size_local + V1.dofmap.index_map.num_ghosts
        print("node number: ", node_number)

        # compute nodal volumes for volume constraint, using lumped mass matrix approach
        u, v = ufl.TrialFunction(V1), ufl.TestFunction(V1)
        mass_form = fem.form(u * v * ufl.dx)
        M = assemble_matrix(mass_form)
        M.assemble()
        # Row-sum lumping
        nodal_vols = np.array(M.getRowSum())  # shape: (num_cg1_dofs,)
        self.nodal_vols = nodal_vols
        self.total_volume = nodal_vols.sum()

        self.mma_solver = MMASolver(
            low_bnd=np.ones(node_number) * (-1.0 + 1e-3),
            up_bnd=np.ones(node_number),
            config=cfg,
        )
        self.mma_solver.add_constraint(
            f=lambda x: vol_constraint_phi(
                x, nodal_vols=nodal_vols, vol_frac=vf,
                total_volume=total_volume, alpha=self.alpha, beta=self.beta
            ),
            df_dx=True,
        )

    def update(
            self,
            design_field: fem.Function,
            objective: ObjectiveResult,
            *,
            alpha: float,
            beta: float,
            **kwargs: Any,
    ) -> fem.Function:
        self.alpha = alpha
        self.beta = beta
        phi_array = design_field.x.array
        dJ_dphi_array = objective.gradient.x.array
        phi_new = self.mma_solver.step(
            x0=phi_array, f0=objective.value, df0_dx=dJ_dphi_array,
            x_min=None, x_max=None,
        )
        phi_new_fn = fem.Function(self.V1, name=design_field.name, dtype=design_field.dtype)
        phi_new_fn.x.array[:] = phi_new
        phi_new_fn.x.scatter_forward()
        return phi_new_fn
