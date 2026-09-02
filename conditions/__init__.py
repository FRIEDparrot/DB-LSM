"""DOLFINx-native condition specifications and encoders."""

from .rectangle import (
    ConditionEncoding,
    NormalizedBoundarySupport,
    NormalizedNodalLoad,
    RectangleConditionSpec,
    build_rectangle_condition_encoding,
)

__all__ = [
    "ConditionEncoding",
    "NormalizedBoundarySupport",
    "NormalizedNodalLoad",
    "RectangleConditionSpec",
    "build_rectangle_condition_encoding",
]
