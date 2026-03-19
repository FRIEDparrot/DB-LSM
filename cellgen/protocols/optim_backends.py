from dataclasses import dataclass
from typing import Any, Literal, Protocol

from dolfinx import fem


@dataclass
class ForwardCastResult:
    """
    Result of casting the level-set field into the active design field.

    For density backends this will typically hold (rho, drho/dphi, meta)
    from `level_set_to_density`. Gradient backends can leave the
    sensitivity/meta fields as None when they are not needed.
    """
    field: fem.Function
    sensitivity: fem.Function | None = None
    meta: dict[str, Any] | None = None


@dataclass
class ObjectiveResult:
    """
    Objective value and its derivative with respect to the active design field.

    The objective can be scalar (e.g. compliance) or element-wise arrays
    when per-cell values are reused by the updater. The gradient matches the
    active design variable: dJ/drho for density backends, dJ/dphi for
    gradient backends.
    """
    objective: Any
    gradient: Any


class DensityLSMBackend(Protocol):
    r"""
    Shared interface for density-based and gradient-based LSM optimization backends.

    Two concrete flavors are expected:

    - Density backend: updates density, requires forward and backward casts between
      :math:`\phi` and :math:`\rho`.
    - Gradient backend: updates :math:`\phi` directly, only needs forward cast.
    """

    backend_type: Literal["density", "gradient"]

    def forward_cast(self, phi: fem.Function) -> ForwardCastResult:
        """
        Map level-set phi into the rho.
        Should be called before objective/gradient evaluation.
        """
        ...

    def set_beta(self, beta: float) -> None:
        """
        Update steepness parameter used in forward/backward casts when the
        scheduler adjusts continuation parameters (e.g., projection sharpness).
        Implementers should store and reuse this value in casting operations.
        """
        ...

    def backward_cast(self, design_field: fem.Function) -> fem.Function:
        """
        Map the active design field back to phi. Density backends should
        convert rho→phi; gradient backends can return the input as-is.
        """
        ...

    def compute_objective(self, design_field: fem.Function) -> ObjectiveResult:
        """
        Return objective J and its derivative with respect to the current
        design field. The derivative type aligns with the backend flavor.
        """
        ...

    def update(
        self,
        design_field: fem.Function,
        objective: ObjectiveResult,
    ) -> fem.Function:
        """
        Update the active design field using the supplied objective/gradient.
        The returned function should be ready for the next iteration.
        """
        ...

    def compute_velocity(
        self,
        phi: fem.Function,
        objective: ObjectiveResult,
    ) -> fem.Function:
        """
        Compute the level-set normal velocity field V_n used for phi updates.

        Density backends can derive V_n via chain rule (dJ/drho -> dJ/dphi),
        while gradient backends can work directly with dJ/dphi.
        """
        ...


    def compute_metrics(self, design_field: fem.Function) -> dict[str, float] | None:
        """
        Optional diagnostic metrics (e.g., compliance, volume fraction).
        Return None when no additional metrics are available.
        """
        ...


class DensityBackend(DensityLSMBackend, Protocol):
    """Density-based backend operating on rho with phi<->rho casting."""

    backend_type: Literal["density"]

    def forward_cast(self, phi: fem.Function) -> ForwardCastResult:
        """Map phi to rho and optionally provide drho/dphi for chain rule."""
        ...

    def backward_cast(self, rho: fem.Function) -> fem.Function:
        """
        Map an updated rho back to a level-set field phi (see `density_to_level_set`).
        """
        ...

    def compute_objective(self, rho: fem.Function) -> ObjectiveResult:
        """Return objective J and dJ/drho for the density field."""
        ...


class GradientBackend(DensityLSMBackend, Protocol):
    """Gradient-based backend updating phi directly."""

    backend_type: Literal["gradient"]

    def forward_cast(self, phi: fem.Function) -> ForwardCastResult:
        """Prepare phi for evaluation (identity or smoothing if needed)."""
        ...

    def compute_objective(self, phi: fem.Function) -> ObjectiveResult:
        """Return objective J and dJ/dphi for the level-set field."""
        ...
