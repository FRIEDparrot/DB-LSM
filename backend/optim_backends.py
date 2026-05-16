from dataclasses import dataclass
from typing import Any, Protocol, Literal, Union, Optional, override

import numpy as np
from dolfinx import fem
import numbers

"""
Protocols and dataclasses for optimizer backends. 
    These are designed to be minimal and flexible,
"""
type OptimBackendType = Literal[
    "density", "level_set", "density_bridged",
]

@dataclass
class ObjectiveResult:
    """
    Objective value and derivative with respect to the active design field.

    The gradient type should be give by `solver_type` being updated (e.g., dJ/drho
        for density updates, shape sensitivity for level-set updates).
    """
    value: Optional[Any]    # the total objective value
    gradient: Union[np.ndarray|fem.Function]


class OptimBackend(Protocol):
    r"""
    Minimal optimizer backend interface: only performs an update step.

    backend_type : the optimization variable, often either "density" or "level_set",
        This marks what gradient type this backend expects and what field it updates.

    .. note::

        For example,
        A "density" backend would expect the gradient to be :math:`dJ/d\rho` and would update :math:`\rho`.
        A "level_set" backend would expect the gradient to be the shape sensitivity :math:`\beta` and would update the level-set field :math:`\phi`.

    solver_type :
        Indicates the expected types for design fields and gradients
        e.g., "ndarray" for density, "Function" for level-set
    """
    backend_type: OptimBackendType
    solver_type: Literal["ndarray", "Function"]

    def update(
        self,
        design_field: Union[np.ndarray|fem.Function],
        objective: ObjectiveResult,
        **kwargs: Any,
    ) -> Union[np.ndarray|fem.Function]:
        """
        Apply one optimizer update on the given design field using the supplied
        objective/gradient. Implementations may consume backend-specific kwargs
        (e.g., filtered fields) and must return the updated design field.

        ************** Design standard **********************

        To reduce the unpack and re-pack process, the design field
            should be the same dtype as the objective, depends on `solver_type` e.g.,

        When design_field is a fem.Function, the objective.gradient should also be a fem.Function defined on the same function space.
        When design_field is a np.ndarray, the objective.gradient should also be a np.ndarray of the same shape.
        """
        ...

"""
We can build Following Backend 
"""

class DensityTypeBackend(OptimBackend):
    """Classic density-based backend updating ``rho`` via gradient descent."""

    backend_type: Literal["density"] = "density"
    solver_type: Literal["ndarray", "Function"]

class DensityBridgedTypeBackend(OptimBackend):
    r"""Density-bridged levelset backend
        updating ``phi`` via gradient transfer. Solve the Hamilton-Jacobi equation
            to determine the evolve of optimization problem.

    .. math::
        \frac{ \partial \mathcal{H}  }{ \partial \phi } =  \frac{\alpha \beta \gamma  e^{-\beta \phi}}{(1 + \gamma e^{- \beta \phi})^{2}}

    For updating level-set :

    .. math::
        \frac{ \partial C }{ \partial \phi } =   - p \rho(\tilde{\phi})_{i}^{p-1} \frac{\alpha \beta \gamma  e^{-\beta \phi}}{(1 + \gamma e^{- \beta \phi})^{2}}

    params in update function:
    - design_field: the level-set field :math:`\phi`.
    - objective
        - value: the total objective value `J`
        - gradient : the transferred gradient (dJ/dphi)
    """
    backend_type: Literal["density_bridged"] = "density_bridged"
    solver_type: Literal["ndarray", "Function"]

    def update(
        self,
        design_field: Union[np.ndarray|fem.Function],
        objective: ObjectiveResult,
        *,
        dc_drho: np.ndarray,
        alpha: float,
        beta: float,
        **kwargs: Any,
    ) -> Union[np.ndarray|fem.Function]:
        ...

class LevelSetTypeBackend(OptimBackend):
    r"""Classic level-set backend updating ``phi`` via velocity advection.

     params in "update" function :
    - design_field: the level-set field :math:`\phi`.
    - gradient : the shape sensitivity :math:`\beta`
    """

    backend_type: Literal["level_set"] = "level_set"
    solver_type: Literal["ndarray", "Function"]

    @override
    def update(
        self,
        design_field: Union[fem.Function],
        objective: ObjectiveResult,
        **kwargs: Any,
    ) -> Union[fem.Function]:
        """
        Apply one optimizer update on the given design field using the supplied
        objective/gradient. Implementations may consume backend-specific kwargs
        (e.g., filtered fields) and must return the updated design field.

        ************** Design standard **********************

        To reduce the unpack and re-pack process, the design field
            should be the same dtype as the objective, depends on `solver_type` e.g.,

        When design_field is a fem.Function, the objective.gradient should also be a fem.Function defined on the same function space.
        When design_field is a np.ndarray, the objective.gradient should also be a np.ndarray of the same shape.
        """
        ...