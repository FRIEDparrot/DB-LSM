import warnings

def oia(delta1: float, delta2: float) -> float:
    r"""Overall improvement agreement between SIMP and level-set updates.

    :param delta1: Current method delta
    :param delta2: Reference method delta
    .. math::

        \text{OIA}_{k} = \frac{\Delta J_{k}^{1}} - \Delta_{k} J_{k}^{2}}{\max \left(\left|\Delta J_{k}^{1}\right|, \left| \Delta J_{k}^{2} \right| \right)}

    Returns ``0.0`` when both deltas are zero to avoid division by zero.
    :return:
        OIA value between -1 and 1
    """
    denom = max(abs(delta1), abs(delta2))
    if denom == 0.0:
        warnings.warn("Division by 0 in OIA computation. Returning 0.0.")
        return 0.0
    return (delta1 - delta2) / denom