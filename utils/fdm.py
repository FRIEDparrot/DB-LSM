import numpy as np 
from typing import Callable 


def finite_difference(f: Callable, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Finite Difference Method (FDM) utilities for solving partial differential equations (PDEs).

    This function computes the numerical gradient of a scalar function `f` at a given point `x` using central differences.

    .. math::
        \\nabla f(x) \\approx \\frac{f(x + \\epsilon) - f(x - \\epsilon)}{2\\epsilon}
    """
    grad = np.zeros_like(x, dtype=float)
    for j in range(len(x)):
        x_fwd = x.copy()
        x_bwd = x.copy()
        x_fwd[j] += eps
        x_bwd[j] -= eps
        grad[j] = (f(x_fwd) - f(x_bwd)) / (2 * eps)
    return grad
