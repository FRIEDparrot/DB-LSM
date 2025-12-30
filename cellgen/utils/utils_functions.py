from ufl import Constant, exp, sqrt, erf, atan, pi
import numpy as np 
from dolfinx import fem

def dirac_delta(x:fem.Function, a: float = 1e-8):
    """
    Approximate the Dirac delta function centered at zero using a narrow Gaussian.

    Parameters
    ----------
    x : Function
        The input function where the Dirac delta is evaluated.
    tol : float, optional
        The tolerance defining the width of the Gaussian approximation. Default is 1e-8.

    Returns
    -------
    Function
        A Function representing the approximate Dirac delta.
    """
    coeff =  1 / sqrt(np.pi * a ** 2) 
    return coeff * exp(- (x / a)** 2)


def heaviside(x:fem.Function, eps: float = 1e-3):
    """
    # Smoothed Heaviside function: H(phi)
    0.5 * (1.0 + 2.0 / pi * atan(phi / epsilon)) 
    """
    return 0.5 * (1.0 + 2.0 / pi * atan(x / eps))

