from dataclasses import dataclass
from typing import Any, Protocol, Literal
from dolfinx import fem

"""
Protocols and dataclasses for optimizer backends. 
    These are designed to be minimal and flexible,
"""

@dataclass
class ObjectiveResult:
    """
    Objective value and derivative with respect to the active design field.

    The gradient should align with the variable being updated (e.g., dJ/drho
    for density updates, shape sensitivity for level-set updates).
    """
    objective: Any
    gradient: Any


class OptimBackend(Protocol):
    r"""
    Minimal optimizer backend interface: only performs an update step.

    backend_type : the optimization variable, often either "density" or "level_set",
        This marks what gradient type this backend expects and what field it updates.

    .. note::

        For example,
        A "density" backend would expect the gradient to be :math:`dJ/d\rho` and would update :math:`\rho`.
        A "level_set" backend would expect the gradient to be the shape sensitivity :math:`\beta` and would update the level-set field :math:`\phi`.
    """
    backend_type: str

    def update(
        self,
        design_field: fem.Function,
        objective: ObjectiveResult,
        **kwargs: Any,
    ) -> fem.Function:
        """
        Apply one optimizer update on the given design field using the supplied
        objective/gradient. Implementations may consume backend-specific kwargs
        (e.g., filtered fields) and must return the updated design field.
        """
        ...

"""
We can build Following Backend 
"""

class DensityTypeBackend(OptimBackend):
    """Classic density-based backend updating ``rho`` via gradient descent."""

    backend_type: Literal["density"] = "density"

class LevelSetTypeBackend(OptimBackend):
    """Classic level-set backend updating ``phi`` via velocity advection."""

    backend_type: Literal["level_set"] = "level_set"