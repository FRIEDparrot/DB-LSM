from ufl import Constant, exp, sqrt, erf, atan, pi
import numpy as np 
from dolfinx import fem

from ufl import Constant, exp, sqrt, erf, atan, pi, conditional, lt, gt
import numpy as np 
from dolfinx import fem


def heaviside(x: fem.Function, h: float=1e-2):
    """
    Smoothed Heaviside function: H(phi)
    
    The smoothing parameter eps should be proportional to mesh size: eps = 2*h
    
    Parameters
    ----------
    x : Function
        The input function
    h : float
        Mesh-dependent smoothing parameter (should be ~2 * minimum cell size)
        
    Returns
    -------
    Function
        Smoothed Heaviside: 0.5 * (1.0 + 2.0 / pi * atan(x / eps))
    """
    eps = h  # Use mesh-dependent smoothing
    return 0.5 * (1.0 + 2.0 / pi * atan(x / eps))

def dirac_delta(x: fem.Function, a: float=1e-2):
    """
    The derivate of heaviside function: delta(phi), 
        used for the conform of the Heaviside function.
    """
    return 2 * a / pi ** 2 *  1/ (x ** 2 + a ** 2) 


def dirac_delta_gaussian(x: fem.Function, a: float=1e-2):
    """
    Approximate the Dirac delta function centered at zero using a narrow Gaussian.
    
    The width parameter 'a' should be proportional to mesh size: a = 2*h
    
    Parameters
    ----------
    x : Function
        The input function where the Dirac delta is evaluated.
    h : float
        Mesh-dependent width parameter (should be ~2 * minimum cell size)

    Returns
    -------
    Function
        A Function representing the approximate Dirac delta.
    """
    coeff = 1 / sqrt(np.pi * a ** 2) 
    return coeff * exp(- (x / a) ** 2) 



# if __name__ == "__main__":
#     # plot  dirac delta conform by plt 
#     import matplotlib.pyplot as plt
#     x = np.linspace(-1, 1, 1000)
#     y = dirac_delta_conform(x, a=0.01) 
#     plt.plot(x, y)
#     plt.title("Dirac Delta Conform")
#     plt.xlabel("x") 
#     plt.ylabel("delta(x)")
#     plt.grid()
#     plt.show()
#     plt.plot(x, y2) 