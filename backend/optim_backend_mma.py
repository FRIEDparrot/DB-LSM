import numpy as np
import

from cellgen.backend import ObjectiveResult
from cellgen.backend.optim_backends import DensityTypeBackend
from cellgen.optim import MMAProblem, MMAConfig

"""
Topology Optimization Using MMA backend
"""

def vol_constraint(x, vols, vol_frac):
    return sum(x * vols - vol_frac * vols)

class MMADensityBackend(DensityTypeBackend):
    def __init__(self, elem_vols: np.ndarray, vf: float =0.4):
        super().__init__()
        cfg = MMAConfig()
        self.mma_problem = MMAProblem(
            x_min=np.ones_like(elem_vols) * 1e-3,
            x_max=np.ones_like(elem_vols),
            config=cfg
        )
        self.mma_problem.add_constraint(
            f=lambda x: vol_constraint(x, elem_vols, vol_frac=vf)
        )

    def update(self,
               design_field: np.ndarray,
               objective: ObjectiveResult,
               **kwargs) -> np.ndarray:
        return self.mma_problem.step_forward(
            design_field, J=objective.objective, dJ_dx=objective.gradient
        )