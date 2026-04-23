from typing import Protocol, NamedTuple, runtime_checkable
import numpy as np
from dolfinx import fem, mesh
from cellgen.top import ForwardCastResult
from cellgen.backend import (
    DensityTypeBackend,
    DensityBridgedTypeBackend,
    LevelSetTypeBackend
)
from cellgen.schedulers import DensityLSMScheduler, UpdateStepType

"""
To avoid circular imports, while keeping interfaces for each problem 
    for the callback function to compute the velocity field in Drivers, 
    
We need to define a Protocol Once we need driver for calling 
    some standard callback function then return Specific Types
    
After that, the Drivers will hooked the protocol reference 
"""

@runtime_checkable
class DensityLSMConfigProtocol(Protocol):
    vol_frac: float
    penalty: float


class DensityLSMOptimTargetResult(NamedTuple):
    rho_filtered: np.ndarray
    J: float
    dJ_drho: np.ndarray
    beta: np.ndarray

class DensityLSMProblemProtocol(Protocol):
    """Problem interface consumed by density/level-set drivers."""

    config: DensityLSMConfigProtocol
    V0: fem.FunctionSpace
    V1: fem.FunctionSpace
    msh: mesh.Mesh
    phi: fem.Function
    density_backend: DensityTypeBackend | None     # Density type backend
    density_bridged_backend: DensityBridgedTypeBackend | None   # Density-bridged level-set backendnd
    levelset_backend: LevelSetTypeBackend   # Level-set type backend
    scheduler: DensityLSMScheduler
    elem_vols: np.ndarray
    elem_mask: np.ndarray
    nodal_mask: np.ndarray

    def forward_cast(self, phi: fem.Function) -> ForwardCastResult:
        ...

    def backward_cast(self, rho: fem.Function) -> fem.Function:
        ...

    def optim_target(self, rho: np.ndarray, return_sens:bool=True) -> DensityLSMOptimTargetResult:
        """
        Protocol for computing the optimization target and its gradient with respect to the density field.

        This should also filter the density
        :param rho: current density field
        :param return_sens: whether to return the sensitivity to compute velocity function
        :return:
            1. rho_filtered :  Filtered input density field (as np.ndarray) for the current design
            2. J: Objective value (as float) for the current design
            3. dJ_drho: Gradient of the objective with respect to the density field (as np.ndarray)
            4. beta: Shape sensitivity (as np.ndarray) for the current design, used for level-set updates
        """
        ...

    def update_level_set(
        self,
        phi: fem.Function,
        beta: fem.Function,
        J: float | None = None,
    ) -> fem.Function:
        ...

    def filter_level_set(self, phi: fem.Function) -> fem.Function:
        ...

    def log_epoch(
        self,
        *,
        method: UpdateStepType,   # actual step type taken in this epoch
        phi_fn: fem.Function,
        objective_val: float,
        elapsed: float,
    ) -> None:
        """
        Record per-epoch metrics from the driver, including method, density stats, and timing.
        Iteration and plateau state can be read from the scheduler.
        """

