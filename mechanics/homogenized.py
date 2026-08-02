import numpy as np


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
