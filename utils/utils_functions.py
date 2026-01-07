from ufl import Constant, exp, sqrt, erf, atan, pi
import numpy as np 
from dolfinx import fem
import ufl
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
    return 0.5 * (1.0 + 2.0 / pi * atan(x / h))

def dirac_delta(x: fem.Function, h: float=1e-2):
    """
    The derivate of heaviside function: delta(phi), 
        used for the conform of the Heaviside function.
    """
    eps = h
    return (1.0 / pi) * eps / (x**2 + eps**2)

def heaviside_cubic(x:  fem.Function, Delta: float, alpha: float = 1.0e-3):
    """
    Cubic Heaviside from the essay. 
    
    Parameters
    ----------
    x : Function
        Input (typically level set phi)
    Delta : float
        Half-width of transition zone
    alpha : float
        Background value outside material (default:  0.0)
        
    H(x) = {
        α,                                                    x < -Δ
        (3(1-α)/4)(x/Δ - x³/3Δ³) + (1+α)/2,                 -Δ ≤ x < Δ
        1,                                                    x ≥ Δ
    }
    """
    return ufl.conditional(
        ufl.lt(x, -Delta),
        alpha,
        ufl.conditional(
            ufl.gt(x, Delta),
            1.0,
            (3.0 * (1.0 - alpha) / 4.0) * (x / Delta - x**3 / (3.0 * Delta**3)) + (1.0 + alpha) / 2.0
        )
    )

def heaviside_cubic_onesided(x: fem.Function, Delta: float, alpha: float = 0.0):
    return ufl.conditional(
        ufl.lt(x, 0.0),
        alpha,
        ufl.conditional(
            ufl.gt(x, Delta),
            1.0,
            alpha + (1.0 - alpha) * (
                1.5 * (x / Delta) - 0.5 * (x**3 / Delta**3)
            )
        )
    )


def dirac_delta_cubic(x: fem.Function, Delta: float, alpha: float = 1e-3):
    """
    Cubic delta function (derivative of Heaviside above).
    
    δ(x) = {
        0,                                      |x| > Δ
        (3(1-α)/4Δ)(1 - x²/Δ²),               |x| ≤ Δ
    }
    """
    return ufl.conditional(
        ufl.Or(ufl.lt(x, -Delta), ufl.gt(x, Delta)),
        0.0,
        (3.0 * (1.0 - alpha) / (4.0 * Delta)) * (1.0 - x**2 / Delta**2)
    )

def dirac_delta_cubic_plus(x: fem.Function, Delta: float):
    """
    One-sided cubic delta function 
    
    only defined for x in [0, Delta] 
    """
    return ufl.conditional(
        ufl.Or(ufl.lt(x, 0.0), ufl.gt(x, Delta)),
        0.0,
        (3.0 / (2.0 * Delta)) * (1.0 - x**2 / Delta**2)
    )
    
def dirac_delta_cubic_minus(x: fem.Function, Delta: float):
    """
    One-sided cubic delta function
    
    only defined for x in [-Delta, 0]
    """
    return ufl.conditional(
        ufl.Or(ufl.lt(x, -Delta), ufl.gt(x, 0.0)),
        0.0,
        (3.0 / (2.0 * Delta)) * (1.0 - x**2 / Delta**2)
    )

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



if __name__ == "__main__":
    import matplotlib.pyplot as plt
    # Create numpy array for x values
    x_vals = np.linspace(-1, 1, 1000)
    
    # Evaluate the UFL expression at each point
    y_vals = []
    for x_val in x_vals:
        # Create a UFL Constant for each x value
        x_ufl = ufl.as_ufl(x_val)
        delta_expr = dirac_delta_cubic_minus(x_ufl, Delta=0.02)
        
        # If you need to evaluate it numerically, you might need to use FEniCS/DOLFINx
        # For a simple symbolic expression, you can try:
        try:
            y_val = float(delta_expr)
        except:
            # Alternative: manually implement the cubic delta for plotting
            y_val = 0.0
        y_vals.append(y_val)

    plt.plot(x_vals, y_vals)
    plt.xlabel("x")
    plt.ylabel("delta(x)")
    plt.grid()
    plt.show()