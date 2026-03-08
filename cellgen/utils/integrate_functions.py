import numpy as np
import ufl
from ufl import exp, sqrt, atan, pi, tanh
from dolfinx import fem
from typing import Any

def heaviside(x: fem.Function):
    r"""Hard Heaviside step function.
    
    This function returns 0 for negative inputs and 1 for non-negative inputs.
    
    .. math::
        H(x) = \begin{cases}
            0, & x < 0 \\
            1, & x \geq 0
        \end{cases}
    return ufl.conditional(ufl.lt(x, 0.0), 0.0, 1.0) is not stable, use sharp smooth instead.
    """
    return heaviside_smooth(x, h=1.0e-6)
    
def heaviside_smooth(x: fem.Function, h: float=1.0e-6):
    r"""Smoothed Heaviside function using arctangent approximation.
    
    This provides a smooth approximation to the unit step function, useful for
    regularizing discontinuous material properties in topology optimization.
    
    .. math::
        H(x) = \frac{1}{2}\left(1 + \frac{2}{\pi}\arctan\left(\frac{x}{\varepsilon}\right)\right)
    
    where :math:`\varepsilon` is the smoothing parameter (h).
    
    .. note::
        The smoothing parameter should be proportional to mesh size: :math:`\varepsilon \approx 2h_{min}`
    
    :param x: The input function (typically a level set function).
    :type x: fem.Function or ufl.core.expr.Expr
    :param h: Mesh-dependent smoothing parameter, should be ~2 * minimum cell size.
    :type h: float
    :return: Smoothed Heaviside function value.
    :rtype: ufl.core.expr.Expr
    """
    return 0.5 * (1.0 + 2.0 / pi * atan(x / h))

def heaviside_smooth_array(x: np.ndarray, h: float=1.0e-6) -> np.ndarray:
    """Smoothed Heaviside for NumPy arrays (matches heaviside_smooth formula)."""
    return 0.5 * (1.0 + 2.0 / np.pi * np.arctan(x / h))

def heaviside_cubic(x:  fem.Function, Delta: float, alpha: float = 1.0e-3):
    r"""Cubic Heaviside function with specified transition zone.
    
    Warning: Using heaviside instead of this cubic version is better for stability.
    
    This is a piecewise smooth approximation with a cubic polynomial in the transition region.
    
    .. math::
        H(x) = \begin{cases}
            \alpha, & x < -\Delta \\
            \frac{3(1-\alpha)}{4}\left(\frac{x}{\Delta} - \frac{x^3}{3\Delta^3}\right) + \frac{1+\alpha}{2}, & -\Delta \leq x < \Delta \\
            1, & x \geq \Delta
        \end{cases}
    
    :param x: Input function (typically level set phi).
    :type x: fem.Function or ufl.core.expr.Expr
    :param Delta: Half-width of the transition zone.
    :type Delta: float
    :param alpha: Background value for void region (default: 1.0e-3).
    :type alpha: float
    :return: Cubic Heaviside function value.
    :rtype: ufl.core.expr.Expr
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

# =================== dirac delta functions ===================
def dirac_delta(x: fem.Function, h: float=1e-2):
    r"""Standard approximation of the Dirac delta function.
    
    This is the derivative of the arctangent-based Heaviside function.
    
    .. math::
        \delta(x) = \frac{1}{\pi} \frac{\varepsilon}{x^2 + \varepsilon^2}
    
    where :math:`\varepsilon` is the smoothing parameter (h).
    
    :param x: The input function where the Dirac delta is evaluated.
    :type x: fem.Function or ufl.core.expr.Expr
    :param h: Mesh-dependent width parameter.
    :type h: float
    :return: Approximate Dirac delta function value.
    :rtype: ufl.core.expr.Expr
    """
    eps = h
    return (1.0 / pi) * eps / (x**2 + eps**2)

def dirac_delta_gaussian(x: fem.Function, a: float=1e-2):
    r"""Gaussian approximation of the Dirac delta function.
    
    This approximates the Dirac delta using a narrow Gaussian centered at zero.
    
    .. math::
        \delta(x) = \frac{1}{\sqrt{\pi a^2}} \exp\left(-\frac{x^2}{a^2}\right)
    
    .. note::
        The width parameter should be proportional to mesh size: :math:`a \approx 2h_{min}`
    
    :param x: The input function where the Dirac delta is evaluated.
    :type x: fem.Function or ufl.core.expr.Expr
    :param a: Mesh-dependent width parameter, should be ~2 * minimum cell size.
    :type a: float
    :return: Gaussian approximation of Dirac delta.
    :rtype: ufl.core.expr.Expr
    """
    coeff = 1 / sqrt(np.pi * a ** 2) 
    return coeff * exp(- (x / a) ** 2) 

def dirac_delta_cubic(x: fem.Function, Delta: float, alpha: float = 1e-3):
    r"""Cubic Dirac delta function (derivative of cubic Heaviside).
    
    This is the derivative of the cubic Heaviside function with symmetric support.
    
    .. math::
        \delta(x) = \begin{cases}
            0, & |x| > \Delta \\
            \frac{3(1-\alpha)}{4\Delta}\left(1 - \frac{x^2}{\Delta^2}\right), & |x| \leq \Delta
        \end{cases}
    
    :param x: The input function where the Dirac delta is evaluated.
    :type x: fem.Function or ufl.core.expr.Expr
    :param Delta: Half-width of the support region.
    :type Delta: float
    :param alpha: Background value parameter (default: 1e-3).
    :type alpha: float
    :return: Cubic Dirac delta function value.
    :rtype: ufl.core.expr.Expr
    """
    return ufl.conditional(
        ufl.Or(ufl.lt(x, -Delta), ufl.gt(x, Delta)),
        0.0,
        (3.0 * (1.0 - alpha) / (4.0 * Delta)) * (1.0 - x**2 / Delta**2)
    )

def dirac_delta_cp(x: fem.Function, Delta: float):
    r"""One-sided cubic Dirac delta function (cubic plus).
    
    This is a one-sided variant useful for boundary integrals in level set methods.
    Only defined for :math:`x \in [0, \Delta]`.
    
    .. math::
        \delta_{cp}(x) = \begin{cases}
            0, & x < 0 \text{ or } x > \Delta \\
            \frac{3}{2\Delta}\left(1 - \frac{x^2}{\Delta^2}\right), & 0 \leq x \leq \Delta
        \end{cases}
    
    This is useful for converting boundary integrals to volume integrals:
    
    .. math::
        \int_{\Gamma} g \, dS = \int_{\Omega} g \, \delta_{cp}(\phi) |\nabla \phi| \, dV
    
    where :math:`\Omega = \{\phi > 0\}`.
    
    :param x: The input function (typically level set phi).
    :type x: fem.Function or ufl.core.expr.Expr
    :param Delta: Width of the support region.
    :type Delta: float
    :return: One-sided cubic delta function value.
    :rtype: ufl.core.expr.Expr
    """
    return ufl.conditional(
        ufl.Or(ufl.lt(x, 0.0), ufl.gt(x, Delta)),
        0.0,
        (3.0 / (2.0 * Delta)) * (1.0 - x**2 / Delta**2)
    )
    
def dirac_delta_cm(x: fem.Function, Delta: float):
    r"""One-sided cubic Dirac delta function (cubic minus).
    
    This is a one-sided variant useful for boundary integrals in level set methods.
    Only defined for :math:`x \in [-\Delta, 0]`.
    
    .. math::
        \delta_{cm}(x) = \begin{cases}
            0, & x < -\Delta \text{ or } x > 0 \\
            \frac{3}{2\Delta}\left(1 - \frac{x^2}{\Delta^2}\right), & -\Delta \leq x \leq 0
        \end{cases}
    
    :param x: The input function (typically level set phi).
    :type x: fem.Function or ufl.core.expr.Expr
    :param Delta: Width of the support region.
    :type Delta: float
    :return: One-sided cubic delta function value (negative side).
    :rtype: ufl.core.expr.Expr
    """
    return ufl.conditional(
        ufl.Or(ufl.lt(x, -Delta), ufl.gt(x, 0.0)),
        0.0,
        (3.0 / (2.0 * Delta)) * (1.0 - x**2 / Delta**2)
    )

def smoothed_sign_function(x: fem.Function, epsilon=1e-6):
    """
    Compute a smoothed sign function for the input array x.
    
    used for sdf re-initialize, given by https://doi.org/10.1006/jcph.1994.1155 
    """
    V = x.function_space
    eps = fem.Constant(V, epsilon)
    return x / ufl.sqrt(x**2 + eps**2)

# =================== 0-1 smooth function ===================
def normalized_heaviside_threshold(x: fem.Function, eta: float, beta: float = 10.0):
    r"""Heaviside approximation of a 0-1 function with adjustable threshold

    This function provides a smooth transition from 0 to 1 around a specified threshold value.
    Only works for x \in [0, 1].

    ...math::
        \hat{s} = \mathcal{H}(\mathcal{F}(s)) = \frac{\tanh (\beta \eta ) +
            \tanh (\beta (\tilde{s} - \eta))}{\tanh (\beta \eta ) + \tanh (\beta ( 1- \eta ))}

    given in https://link.springer.com/article/10.1007/s00158-020-02527-1

    :param x: The input function (typically level set phi).
    :param eta: The threshold value (0-1).
    :param beta: The steepness parameter controlling the sharpness of the transition (default: 10.0).
    """
    num = tanh(beta * eta) + tanh(beta * (x - eta))
    den = tanh(beta * eta) + tanh(beta * (1.0 - eta))
    return num / den
