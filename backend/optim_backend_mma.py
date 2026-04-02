import numpy as np

from cellgen.backend import ObjectiveResult
from cellgen.backend.optim_backends import DensityTypeBackend, LevelSetTypeBackend
from cellgen.optim import MMASolver, MMAConfig

"""
Topology Optimization Using MMA backend
"""

def vol_constraint(x, vols, vol_frac):
    """
    V/V_total < vol_frac
    :param x:
    :param vols:
    :param vol_frac:
    :return:
    """
    res = (np.sum(x * vols)/np.sum(vols) -  vol_frac)   # scale this constraint to make it more effective
    return res

def vol_constraint_derivative(x, vols):
    return vols

class MMADensityBackend(DensityTypeBackend):
    def __init__(self, elem_vols: np.ndarray, vf: float =0.4):
        super().__init__()
        cfg = MMAConfig()
        self.mma_problem = MMASolver(
            low_bnd=np.ones_like(elem_vols) * 1e-3,
            up_bnd=np.ones_like(elem_vols),
            config=cfg
        )
        self.mma_problem.add_constraint(
            f=lambda x: vol_constraint(x, vols=elem_vols, vol_frac=vf),
            df_dx=lambda x: vol_constraint_derivative(x, vols=elem_vols),
        )

    def update(self,
               design_field: np.ndarray,
               objective: ObjectiveResult,
               **kwargs) -> np.ndarray:
        return self.mma_problem.step(
            x0=design_field, f0=objective.value, df0_dx=objective.gradient,
            x_min=None, x_max=None,
        )

class MMALevelSetBackend(LevelSetTypeBackend):
    def __init__(self, elem_vols: np.ndarray, vf: float =0.4):
        super().__init__()
        cfg = MMAConfig()
        self.mma_problem = MMASolver(
            low_bnd=np.ones_like(elem_vols) * 1e-3,
            up_bnd=np.ones_like(elem_vols),
            config=cfg
        )
        self.mma_problem.add_constraint(
            f=lambda x: vol_constraint(x, vols=elem_vols, vol_frac=vf),
            df_dx=lambda x: vol_constraint_derivative(x, vols=elem_vols),
        )
