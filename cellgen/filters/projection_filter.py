from dolfinx import fem
from ufl import tanh

r"""
Projection Filter used in TopCut :
    https://link.springer.com/article/10.1007/s00158-020-02527-1
    
This filter the density result by binary dilation and erosion, returns 
    3 functions: blueprint, eroded, dilated. The blueprint is the original projection result,

This filter is just give a smooth for variable, and also returns the dilation and erosion
        
.. math::
    \hat{s} = \mathcal{H}(\tilde{s}) = \frac{\tanh (\beta \eta ) +  \tanh (\beta (\tilde{s} - \eta))}{\tanh (\beta \eta ) + \tanh (\beta ( 1- \eta ))}    

Often a distance-based filter should be applied on the design variable before this filter.
    you can do it by just applying `DistanceBasedFilters` before it.
    
Drawback : since this must need the data x to be centered at 0.5, this not satisfy our 
    density-based levelset updating strategy. Since the center should be (vol_frac, vol_frac)
"""

def tanh_projection(
    x: fem.Function,
    eta: float,
    beta: float = 10.0,
):
    r"""Tanh projection is also smooth Heaviside approximation of a 0-1 function with adjustable threshold
    given in https://link.springer.com/article/10.1007/s00158-020-02527-1

    This function provides a smooth transition from 0 to 1 around a specified threshold value.
    Since this only works for x \in [0, 1]. so we can add a projection

    ...math::
        \hat{s} = \mathcal{H}(\mathcal{F}(s)) = \frac{\tanh (\beta \eta ) +
            \tanh (\beta (\tilde{s} - \eta))}{\tanh (\beta \eta ) + \tanh (\beta ( 1- \eta ))}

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

        :param beta:
        :param delta: threshold to make dilation and erosion, larger delta
            gives more dilation and erosion
        :param eta: middle value used as level set threshold for projection,
            we can use 0.5 for (0, 1) levelset, but we suggest using volume fraction here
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

        x_dilated  = tanh_projection(x_nom, self.eta - self.delta, self.beta)
        x_eroded   = tanh_projection(x_nom, self.eta + self.delta, self.beta)
        x_blueprint = tanh_projection(x_nom, self.eta, self.beta)

        # re-cast to original range
        x_blueprint = x_blueprint * (x_max - x_min) + x_min
        x_eroded = x_eroded * (x_max - x_min) + x_min
        x_dilated = x_dilated * (x_max - x_min) + x_min
        return x_blueprint, x_eroded, x_dilated

