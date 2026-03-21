def oia(delta1: float, delta2: float) -> float:
    r"""Overall improvement agreement between SIMP and level-set updates.

    .. math::

        \text{OIA}_{k} = \frac{\Delta J_{k}^{\text{SIMP}} - \Delta_{k} J_{k}^{H-J}}{\max \left(\left|\Delta J_{k}^{SIMP}\right|, \left| \Delta J_{k}^{H-J} \right| \right)}

    Returns ``0.0`` when both deltas are zero to avoid division by zero.
    """
    denom = max(abs(delta1), abs(delta2))
    if denom == 0.0:
        return 0.0
    return (delta1 - delta2) / denom