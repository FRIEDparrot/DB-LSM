import numpy as np

from cellgen.utils.integrate_functions import sigmoid

"""
Implement of the threshold projection filter for smoothing of the level-set projection density function.
"""

def threshold_heaviside(x:np.ndarray, eta, beta, tau):
    """
    Threshold heaviside smooth function, do it at center of (eta, eta)

    :param x:
    :param eta: threshold value, should be in (0, 1), we suggest using volume fraction here
    :param beta: steepness value, larger beta gives sharper transition
    :param tau: offset, > 0 is dilated , < 0 is eroded
    :return:
    """
    s = sigmoid(beta * (x - eta + tau))
    num = eta * s
    den = 1.0 - eta + (2.0 * eta - 1.0) * s
    den = np.maximum(den, 1e-8) 
    return np.clip(num / den, 0.0, 1.0)

def threshold_heaviside_grad(x: np.ndarray, eta, beta, theta):
    s = sigmoid(beta * (x - eta + theta))
    num = eta * s
    den = 1.0 - eta + (2.0 * eta - 1.0) * s
    den = np.maximum(den, 1e-8)

    # ds/dx
    ds = beta * s * (1.0 - s)

    # y = num/den, dy/ds = (eta*den - num*(2eta-1))/den^2
    dy_ds = (eta * den - num * (2.0 * eta - 1.0)) / (den ** 2)
    dy_dx = dy_ds * ds
    return dy_dx

class ThresholdProjectionFilter:
    r"""
    Thresholded projection filter for smoothing of the level-set projection density function.
        This can be used for smoothing density function casted from level-set.
    - 1. Filter goes through (eta, eta), where eta should be volume fraction, preserving the geometry.
    - 2. The steepness of the transition can be controlled by beta, larger beta gives sharper transition.

    .. math::

        F(s) =  \frac{\eta \sigma  (\beta ( x - \eta + \theta )) }{1 -\eta  + (2 \eta - 1 ) \sigma (x - \eta + \theta )}

    Where :math:`\sigma` is sigmoid function, given by :

    .. math::

        \sigma(x) = \frac{1}{1 + e^{-x}}

    :param beta: steepness value, larger beta gives sharper transition

    :param eta: middle value used as level set threshold for projection,
        we can use 0.5 for (0, 1) levelset, but we suggest using volume fraction here

    Projection filter helps :
    1. push grayscale toward 0/1, improves late-stage convergence to crisp topology.
    2. give cleaner boundaries

    """
    def __init__(self, beta=10.0, eta=0.5):
        self.beta = beta
        self.eta = eta

    def apply(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Apply the threshold projection filter to the input function x.

        :param x: The input function (typically a density function).
        :return: The projected function after applying the threshold projection filter.
        """
        x_new = threshold_heaviside(x, eta=self.eta, beta=self.beta, tau=0.0)
        dx_new = threshold_heaviside_grad(x, eta=self.eta, beta=self.beta, theta=0.0)
        return x_new, dx_new

    def apply_with_offset(self, x: np.ndarray, offset=0.01):
        """

        :param x:
        :param offset: threshold to make dilation and erosion, larger delta gives more dilation and erosion
        :return:
        """
        x_proj = threshold_heaviside(x, eta=self.eta, beta=self.beta, tau=0.0)
        x_dilated = threshold_heaviside(x, eta=self.eta, beta=self.beta, tau=offset)
        x_eroded = threshold_heaviside(x, eta=self.eta, beta=self.beta, tau=-offset)
        return x_proj, x_eroded, x_dilated
