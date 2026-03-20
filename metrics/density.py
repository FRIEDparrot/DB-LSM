from __future__ import annotations

from typing import Optional

import numpy as np
from dolfinx import fem


def mnd(rho: fem.Function, rho_min: float = 1e-3, rho_max: float = 1.0):
    r"""MND (Mean Non-discreteness) - measures deviation from 0/1

    .. math::
        \text{MND} = \frac{1}{N} \times 4  \rho \times  (1 - \rho )
    """
    rho_norm = (rho.x.array - rho_min) / (rho_max - rho_min)
    return np.mean(4 * rho_norm * (1 - rho_norm))  # 0=B&W, 1=fully gray


def gsr(
    rho: fem.Function,
    design_mask: np.ndarray | None = None,
    rho_min: float = 1e-3,
    rho_max: float = 1.0,
    eps: float = 0.05,
) -> float:
    r"""
    GSR(Gray scale ratio) for the current density field.

    .. math::
        \text{GSR} =  \frac{1}{N} \sum ( \rho > \rho_{\min} + \epsilon \quad  \&\quad  \rho < \rho_{\max} - \epsilon  )

    :param rho: current density field.
    :param design_mask: Boolean array where True indicates designable elements. If None, all elements are considered designable.
    :param rho_min: minimum density value (void).
    :param rho_max: maximum density value (solid).
    :param eps: epsilon parameter.
    :return: gray scale ratio, a value between 0 and 1 where
             0 indicates a fully black-and-white design and values closer to 1 indicate more gray areas.
    """
    eps_frac = eps * (rho_max - rho_min)
    rho_array = rho.x.array[design_mask] if design_mask is not None else rho.x.array[:]
    gray_ratio = (rho_array > rho_min + eps_frac) & (rho_array < rho_max - eps_frac)
    return float(np.mean(gray_ratio))


def topology_activity_index(current_area: float, previous_area: Optional[float]) -> Optional[float]:
    r"""topology_activity_index (TAI)
    Compute relative interface-area change between iterations.

    .. math::

        \text{TAI} = \frac{|\Gamma_{k} | - \left| \Gamma_{k -1 } \right|}{\left| \Gamma_{k - 1}\right|}

    Returns ``None`` when no previous area is available or the previous area is zero.
    """
    if previous_area is None or previous_area == 0.0:
        return None
    return (current_area - previous_area) / previous_area


def oia(delta_simp: float, delta_hj: float) -> float:
    r"""Overall improvement agreement between SIMP and level-set updates.

    .. math::

        \text{OIA}_{k} = \frac{\Delta J_{k}^{\text{SIMP}} - \Delta_{k} J_{k}^{H-J}}{\max \left(\left|\Delta J_{k}^{SIMP}\right|, \left| \Delta J_{k}^{H-J} \right| \right)}

    Returns ``0.0`` when both deltas are zero to avoid division by zero.
    """
    denom = max(abs(delta_simp), abs(delta_hj))
    if denom == 0.0:
        return 0.0
    return (delta_simp - delta_hj) / denom


def compute_interface_area(self, rho, threshold, window=0.05):
    rho_arr = rho.x.array
    mask = np.abs(rho_arr - threshold) <= window
    vols = self.elem_vols[mask]
    dim = self.msh.topology.dim
    area_equiv = np.power(vols, (dim - 1) / dim)
    return float(np.sum(area_equiv))
