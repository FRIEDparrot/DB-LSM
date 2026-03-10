from dolfinx import fem
from ufl import tanh

"""
Filter the level-Set result by binary dilation and erosion
"""

def tanh_projection(
    x: fem.Function,
    eta: float,
    beta: float = 10.0,
):
    r"""Heaviside approximation of a 0-1 function with adjustable threshold

    This function provides a smooth transition from 0 to 1 around a specified threshold value.
    Since this only works for x \in [0, 1]. so we can add a projection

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

class ProjectionFilter:
    def __init__(self,
        beta:float=10.0,
        delta:float=0.05,
        eta=0.5,
        cut=False,
        ):
        """
        Projection Filter used in TopCut :
            see https://link.springer.com/article/10.1007/s00158-020-02527-1

        :param beta:
        :param delta:
        :param eta: middle value used as level set threshold for projection, 0.5 for 0-1 level set.
        """
        self.delta = delta
        self.beta = beta
        self.eta = eta
        self.cut = cut

    def apply(self,
        x: fem.Function, x_min: float=0.0, x_max: float=1.0
    ):
        """

        :param x:
        :param x_min: The minimum x value (0-1).
        :param x_max: The maximum x value (0-1).
        :return: tuple of (phi_blueprint, phi_eroded, phi_dilated)
        """
        x_nom = (x - x_min) / (x_max - x_min)

        phi_dilated  = tanh_projection(x_nom, self.eta - self.delta, self.beta)
        phi_eroded   = tanh_projection(x_nom, self.eta + self.delta, self.beta)
        phi_blueprint = tanh_projection(x_nom, self.eta, self.beta)

        # re-cast to original range
        phi_blueprint = phi_blueprint * (x_max - x_min) + x_min
        phi_eroded = phi_eroded * (x_max - x_min) + x_min
        phi_dilated = phi_dilated * (x_max - x_min) + x_min
        return phi_blueprint, phi_eroded, phi_dilated

