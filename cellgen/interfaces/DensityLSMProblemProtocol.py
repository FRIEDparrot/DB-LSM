from typing import Protocol
import numpy as np
from dolfinx import fem, mesh

from cellgen.optim import OptimBackend, LevelSetTypeBackend
from cellgen.schedulers import DensityLSMScheduler

"""
To avoid circular imports, while keeping interfaces for each problem 
    for the callback function to compute the velocity field in Drivers, 
    
We need to define a Protocol Once we need driver for calling 
    some standard callback function then return Specific Types
    
After that, the Drivers will hooked the protocol reference 
"""

type ForwardCastResult = tuple[fem.Function, fem.Function, dict | None]

class DensityLSMProblemProtocol(Protocol):
    """Problem interface consumed by density/level-set drivers."""

    config: object
    V0: fem.FunctionSpace
    V1: fem.FunctionSpace
    msh: mesh.Mesh
    phi: fem.Function
    density_backend: OptimBackend           # Any backend
    levelset_backend: LevelSetTypeBackend   # Level-set type backend
    scheduler: DensityLSMScheduler

    def forward_cast(self, phi: fem.Function) -> ForwardCastResult:
        ...

    def backward_cast(self, rho: fem.Function) -> fem.Function:
        ...

    def optim_target(self, rho: fem.Function) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ...

    def update_density(
        self,
        rho: np.ndarray,
        J: np.ndarray,
        dJ_drho: np.ndarray,
    ) -> np.ndarray:
        ...

    def update_level_set(
        self,
        phi: fem.Function,
        J: np.ndarray,
        beta: np.ndarray,
    ) -> fem.Function:
        ...

