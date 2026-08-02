import numpy as np
import ufl


def strain_to_voigt(epsilon):
    r"""Return the engineering-strain Voigt vector of ``epsilon``.

    The component order is ``[xx, yy, xy]`` in 2-D and
    ``[xx, yy, zz, xy, xz, yz]`` in 3-D. Shear entries are engineering
    strains, so they contain the factor two.
    """
    dim = epsilon.ufl_shape[0]
    if dim == 2:
        # 2x2 strain
        return ufl.as_vector((epsilon[0, 0], epsilon[1, 1], 2 * epsilon[0, 1]))
    if dim == 3:
        # 3x3 strain
        return ufl.as_vector(
            (
                epsilon[0, 0],
                epsilon[1, 1],
                epsilon[2, 2],
                2 * epsilon[0, 1],
                2 * epsilon[0, 2],
                2 * epsilon[1, 2],
            )
        )
    raise ValueError("stress_e_c66 supports only two- and three-dimensional strains.")


def stress_from_voigt(sigma_voigt, dim: int):
    r"""Return the symmetric stress tensor associated with ``sigma_voigt``.

    Stress shear entries are not engineering-scaled. The input component order
    is the same as :func:`strain_to_voigt`.
    """
    if dim == 2:
        return ufl.as_matrix(
            ((sigma_voigt[0], sigma_voigt[2]), (sigma_voigt[2], sigma_voigt[1]))
        )
    if dim == 3:
        return ufl.as_matrix(
            (
                (sigma_voigt[0], sigma_voigt[3], sigma_voigt[4]),
                (sigma_voigt[3], sigma_voigt[1], sigma_voigt[5]),
                (sigma_voigt[4], sigma_voigt[5], sigma_voigt[2]),
            )
        )
    raise ValueError("stress_e_c66 supports only two- and three-dimensional strains.")


def stress_e_c66(C, epsilon):
    r"""Compute stress from a two- or three-dimensional Voigt stiffness matrix.

    ``C`` is a 3-by-3 matrix in 2-D or a 6-by-6 matrix in 3-D. Its strain
    vector uses engineering shear components and the ordering
    ``[xx, yy, xy]`` in 2-D or ``[xx, yy, zz, xy, xz, yz]`` in 3-D.
    Consequently, ``C`` maps the engineering-strain vector to the physical
    stress vector without any additional shear scaling.

    :param C: Homogenized or local stiffness matrix in Voigt notation.
    :param epsilon: Symmetric strain tensor.
    :return: Symmetric Cauchy stress tensor.
    """
    dim = epsilon.ufl_shape[0]
    expected_size = 3 if dim == 2 else 6 if dim == 3 else None
    if expected_size is None:
        raise ValueError("stress_e_c66 supports only two- and three-dimensional strains.")

    C_shape = C.ufl_shape if hasattr(C, "ufl_shape") else np.shape(C)
    if C_shape != (expected_size, expected_size):
        raise ValueError(
            f"Expected a {expected_size}x{expected_size} Voigt stiffness matrix "
            f"for {dim}-D strain, received {C_shape}."
        )

    C_ufl = C if hasattr(C, "ufl_shape") else ufl.as_matrix(C)
    sigma_voigt = ufl.dot(C_ufl, strain_to_voigt(epsilon))
    return stress_from_voigt(sigma_voigt, dim)
