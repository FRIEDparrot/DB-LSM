r"""Hashin--Shtrikman bounds for two-dimensional isotropic porous solids.

For a solid phase with bulk modulus ``K_s`` and shear modulus ``G_s`` and a
void phase, the nontrivial two-dimensional Hashin--Shtrikman bounds are the
upper bounds

.. math::

   K_{HS}^{+}(\rho) = \frac{K_s G_s\rho}
       {K_s(1-\rho)+G_s}, \qquad
   G_{HS}^{+}(\rho) = \frac{K_s G_s\rho}
       {(K_s+2G_s)(1-\rho)+K_s}.

Here ``rho`` is the solid volume fraction. The corresponding lower bounds are
zero because the second phase is void. In two dimensions,
``K_s = E_s / (2 (1 - nu_s))`` and ``G_s = E_s / (2 (1 + nu_s))``.
"""

from __future__ import annotations

import numpy as np


def _validate_solid_material(
    youngs_modulus: float, poisson_ratio: float
) -> tuple[float, float]:
    """Validate and normalize the parameters of a stable 2D isotropic solid."""
    youngs_modulus = float(youngs_modulus)
    poisson_ratio = float(poisson_ratio)
    if not np.isfinite(youngs_modulus) or youngs_modulus <= 0.0:
        raise ValueError("youngs_modulus must be finite and positive.")
    if not np.isfinite(poisson_ratio) or not -1.0 < poisson_ratio < 1.0:
        raise ValueError("poisson_ratio must be finite and strictly between -1 and 1 in 2D.")
    return youngs_modulus, poisson_ratio


def _validate_solid_volume_fraction(solid_volume_fraction: float | np.ndarray) -> np.ndarray:
    """Return a finite solid-volume fraction array in the closed unit interval."""
    fraction = np.asarray(solid_volume_fraction, dtype=float)
    if not np.all(np.isfinite(fraction)) or np.any((fraction < 0.0) | (fraction > 1.0)):
        raise ValueError("solid_volume_fraction must contain finite values in [0, 1].")
    return fraction


def hashin_shtrikman_upper_moduli_2d(
    youngs_modulus: float,
    poisson_ratio: float,
    solid_volume_fraction: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute the 2D Hashin--Shtrikman upper bulk and shear moduli.

    The composite consists of an isotropic solid and void. The lower Hashin--
    Shtrikman bulk and shear bounds for this two-phase system are both zero.

    :param youngs_modulus: Young's modulus of the solid phase, ``E_s > 0``.
    :param poisson_ratio: Poisson's ratio of the solid phase, ``-1 < nu_s < 1``.
    :param solid_volume_fraction: Solid fraction ``rho`` in ``[0, 1]``; scalar
        or array-like.
    :return: ``(K_HS_upper, G_HS_upper)``. Each result has the broadcast shape
        of ``solid_volume_fraction`` (a zero-dimensional array for a scalar).

    .. math::

       K_s = \frac{E_s}{2(1-\nu_s)}, \quad
       G_s = \frac{E_s}{2(1+\nu_s)},

       K_{HS}^{+}(\rho) = \frac{K_sG_s\rho}{K_s(1-\rho)+G_s}, \quad
       G_{HS}^{+}(\rho) = \frac{K_sG_s\rho}
           {(K_s+2G_s)(1-\rho)+K_s}.
    """
    youngs_modulus, poisson_ratio = _validate_solid_material(
        youngs_modulus, poisson_ratio
    )
    fraction = _validate_solid_volume_fraction(solid_volume_fraction)

    bulk_solid = youngs_modulus / (2.0 * (1.0 - poisson_ratio))
    shear_solid = youngs_modulus / (2.0 * (1.0 + poisson_ratio))
    solid_product = bulk_solid * shear_solid

    bulk_upper = solid_product * fraction / (
        bulk_solid * (1.0 - fraction) + shear_solid
    )
    shear_upper = solid_product * fraction / (
        (bulk_solid + 2.0 * shear_solid) * (1.0 - fraction) + bulk_solid
    )
    return np.asarray(bulk_upper), np.asarray(shear_upper)


def hashin_shtrikman_youngs_modulus_upper_2d(
    youngs_modulus: float,
    poisson_ratio: float,
    solid_volume_fraction: float | np.ndarray,
    effective_poisson_ratio: float | np.ndarray,
) -> np.ndarray:
    r"""Return the 2D Hashin--Shtrikman upper envelope in ``(nu_eff, E_eff)``.

    In two dimensions, ``K = E / (2 (1 - nu))`` and
    ``G = E / (2 (1 + nu))``. Applying the separate bulk and shear upper bounds
    therefore gives ``E_HS+(nu) = min(2(1-nu) K_HS+, 2(1+nu) G_HS+)``. This
    function evaluates that envelope for each supplied solid fraction and
    effective Poisson ratio.

    :param youngs_modulus: Young's modulus of the solid phase, ``E_s > 0``.
    :param poisson_ratio: Poisson's ratio of the solid phase, ``-1 < nu_s < 1``.
    :param solid_volume_fraction: Solid fraction ``rho`` in ``[0, 1]``.
    :param effective_poisson_ratio: Effective Poisson ratio ``nu_eff`` in
        ``[-1, 1]``; scalar or array-like and broadcast-compatible with the
        solid fraction.
    :return: Upper-bound Young's modulus in the broadcast shape of the inputs.
    """
    fraction = _validate_solid_volume_fraction(solid_volume_fraction)
    nu_effective = np.asarray(effective_poisson_ratio, dtype=float)
    if not np.all(np.isfinite(nu_effective)) or np.any(
        (nu_effective < -1.0) | (nu_effective > 1.0)
    ):
        raise ValueError("effective_poisson_ratio must contain finite values in [-1, 1].")
    fraction, nu_effective = np.broadcast_arrays(fraction, nu_effective)

    bulk_upper, shear_upper = hashin_shtrikman_upper_moduli_2d(
        youngs_modulus, poisson_ratio, fraction
    )
    return np.asarray(
        np.minimum(
            2.0 * (1.0 - nu_effective) * bulk_upper,
            2.0 * (1.0 + nu_effective) * shear_upper,
        )
    )
