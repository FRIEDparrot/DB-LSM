import numpy as np

from cellgen.backend.optim_backends import DensityTypeBackend
from cellgen.optim import MMAProblem, MMAConfig

"""
Topology Optimization Using MMA backend

"""

class DensityMMA(MMAProblem):
    def __init__(self, config: MMAConfig):
        cfg = MMAConfig(
            s0=0.5,
            s=0.7,
        )
        super().__init__(config)

    def objective_function(self, x):
        return self.compliance(x)

    def objective_function_derivative(self, x: np.ndarray):

    def constraint(self, x):
        return self.volume_fraction(x) - self.config.volume_fraction


class DensityMMABackend(DensityTypeBackend):
    def __init__(self, config: MMAConfig):
        super().__init__(config)
        self.problem = DensityMMA(config)

    def update(self, x: np.ndarray) -> np.ndarray:
        return self.problem.update(x)