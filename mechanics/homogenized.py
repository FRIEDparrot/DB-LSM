import numpy as np


def _stiffness_array(stiffness: np.ndarray) -> tuple[np.ndarray, int]:
    C = np.asarray(stiffness, dtype=float)
    dim = 2 if C.shape[:2] == (3, 3) else 3 if C.shape[:2] == (6, 6) else None
    if dim is None or not np.all(np.isfinite(C)):
        raise ValueError("Expected finite stiffness with leading shape [3, 3] or [6, 6].")
    return C, dim


def bulk_modulus(stiffness: np.ndarray) -> float | np.ndarray:
    r"""Compute the hydrostatic bulk response directly from C_H.

    In 2D, K = (C_1111 + C_1122 + C_2211 + C_2222) / 4.
    In 3D, K = sum(C_iijj, i,j=1..3) / 9. The same linear contraction
    applied to dC_H/drho gives dK/drho, including signed sensitivities.

    :param stiffness: Engineering-Voigt C_H [3, 3] or [6, 6], or its
        sensitivities [3, 3, ...] / [6, 6, ...], with normal components first.
    :return: Scalar bulk modulus, or an array with the trailing input shape.
    """
    C, dim = _stiffness_array(stiffness)
    value = C[:dim, :dim].sum(axis=(0, 1)) / dim ** 2
    return float(value) if C.ndim == 2 else value


def shear_modulus(stiffness: np.ndarray) -> float | np.ndarray:
    """Compute xy shear in 2D or the mean xy/xz/yz shear response in 3D.

    The response is C_1212 in 2D and (C_1212 + C_1313 + C_2323) / 3
    in 3D. Engineering shear ordering is xy (2D) or xy, xz, yz (3D).
    This linear contraction also computes dG/drho directly from dC_H/drho.

    :param stiffness: C_H [3, 3] or [6, 6], or its sensitivities with
        additional trailing axes. Isotropy is not assumed.
    :return: Scalar shear response, or an array with the trailing input shape.
    """
    C, dim = _stiffness_array(stiffness)
    value = np.mean([C[i, i] for i in range(dim, len(C))], axis=0)
    return float(value) if C.ndim == 2 else value


def moduli_to_properties(bulk: float, shear: float, *, dim: int) -> dict[str, float]:
    """Convert bulk and shear moduli to isotropic-equivalent E and nu.

    :param bulk: Positive finite bulk modulus K.
    :param shear: Positive finite shear modulus G.
    :param dim: Spatial dimension, 2 or 3; selects the conversion convention.
    :return: Scalar bulk_modulus, shear_modulus, youngs_modulus, poisson_ratio.
        Equivalent E and nu do not imply that an anisotropic C_H is isotropic.
    """
    bulk, shear = float(bulk), float(shear)
    if not np.isfinite(bulk) or not np.isfinite(shear) or bulk <= 0 or shear <= 0:
        raise ValueError("Bulk and shear moduli must be positive and finite.")
    if dim not in (2, 3):
        raise ValueError("dim must be 2 or 3.")
    if dim == 2:
        youngs, poisson = 4 * bulk * shear / (bulk + shear), (bulk - shear) / (bulk + shear)
    else:
        youngs = 9 * bulk * shear / (3 * bulk + shear)
        poisson = (3 * bulk - 2 * shear) / (2 * (3 * bulk + shear))
    return {"bulk_modulus": bulk, "shear_modulus": shear,
            "youngs_modulus": float(youngs), "poisson_ratio": float(poisson)}


def isotropic_parameters_from_stiffness(C_H, *, dim: int, rtol: float = 1e-8, atol: float = 1e-10):
    r"""Return ``(E, nu, mu, lmbda)`` when ``C_H`` is isotropic.

    The two-dimensional relation assumes plane strain, consistent with the
    existing isotropic constitutive model. A homogenized matrix that does not
    have isotropic symmetry raises :class:`ValueError`; it must be retained as
    a full Voigt stiffness matrix and evaluated with :func:`stress_e_c66`.
    """
    C_H = np.asarray(C_H, dtype=float)
    expected_size = 3 if dim == 2 else 6 if dim == 3 else None
    if expected_size is None:
        raise ValueError("Only two- and three-dimensional stiffness matrices are supported.")
    if C_H.shape != (expected_size, expected_size):
        raise ValueError(
            f"Expected a {expected_size}x{expected_size} stiffness matrix, "
            f"received {C_H.shape}."
        )

    if not np.allclose(C_H, C_H.T, rtol=rtol, atol=atol):
        raise ValueError("C_H must be symmetric before extracting isotropic parameters.")

    if dim == 2:
        lmbda = C_H[0, 1]
        mu = C_H[2, 2]
        expected = np.array(
            ((lmbda + 2 * mu, lmbda, 0.0), (lmbda, lmbda + 2 * mu, 0.0), (0.0, 0.0, mu))
        )
    else:
        lmbda = C_H[0, 1]
        mu = C_H[3, 3]
        expected = np.array(
            (
                (lmbda + 2 * mu, lmbda, lmbda, 0.0, 0.0, 0.0),
                (lmbda, lmbda + 2 * mu, lmbda, 0.0, 0.0, 0.0),
                (lmbda, lmbda, lmbda + 2 * mu, 0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0, mu, 0.0, 0.0),
                (0.0, 0.0, 0.0, 0.0, mu, 0.0),
                (0.0, 0.0, 0.0, 0.0, 0.0, mu),
            )
        )

    if not np.allclose(C_H, expected, rtol=rtol, atol=atol):
        raise ValueError(
            "C_H is anisotropic and cannot be represented exactly by a single "
            "Young's modulus and Poisson ratio. Use C_H with stress_e_c66."
        )

    E = mu * (3 * lmbda + 2 * mu) / (lmbda + mu)
    nu = lmbda / (2 * (lmbda + mu))
    return E, nu, mu, lmbda
