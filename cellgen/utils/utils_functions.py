from firedrake import Function, Constant, exp, sqrt, erf
import numpy as np 


def dirac_delta(x: Function, a: float = 1e-8) -> Function:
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
    a = Constant(a)
    coeff =  1 / sqrt(np.pi * a ** 2) 
    return coeff * exp(- (x / a)** 2)


def heaviside(x: Function, a: float = 1e-8) -> Function:
    """
    Approximate the Heaviside step function using a smooth transition.

    Parameters
    ----------
    x : Function
        The input function where the Heaviside function is evaluated.
    tol : float, optional
        The tolerance defining the width of the transition region. Default is 1e-8.

    Returns
    -------
    Function
        A Function representing the approximate Heaviside step function.
    """
    return 0.5 * (1 + 1.0 * erf(x / (sqrt(2) * Constant(a))))
    