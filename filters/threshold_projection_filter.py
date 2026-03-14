

r"""
Thresholded projection filter for smoothing of the level-set projection density function.
    This can be used for smoothing density function casted from level-set.
- 1. Filter goes through (eta, eta), where eta should be volume fraction, preserving the geometry.
- 2. The steepness of the transition can be controlled by beta, larger beta gives sharper transition.


..math::
    F(s)= \frac{\alpha \sigma (\beta (x - \eta))}{1 + (\alpha - 1) \sigma( \beta ( x - \eta ))} = \frac{\eta \sigma  (\beta ( x - \eta )) }{1 -\eta  + (2 \eta - 1 ) \sigma (x - \eta)})

Where \sigma is sigmoid function, given by :

..math::
    \sigma(x) = \frac{1}{1 + e^{-x}}
"""
