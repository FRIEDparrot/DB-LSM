import numpy as np 
from typing import Callable 

"""
Finite Difference Method (FDM) utilities for solving partial differential equations (PDEs).
"""
def finite_difference(f: Callable, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(x, dtype=float)
    for j in range(len(x)):
        x_fwd = x.copy()
        x_bwd = x.copy()
        x_fwd[j] += eps
        x_bwd[j] -= eps
        grad[j] = (f(x_fwd) - f(x_bwd)) / (2 * eps)
    return grad
