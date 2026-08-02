import numpy as np
import ufl


def tensor_to_voigt(tensor, *, engineering_shear: bool = False):
    r"""Return the Voigt vector of a symmetric tensor.

    The component order is ``[xx, yy, xy]`` in 2-D and
    ``[xx, yy, zz, xy, xz, yz]`` in 3-D. Set ``engineering_shear`` to
    ``True`` to multiply shear entries by two, as required for engineering
    strain vectors.
    """
    dim = tensor.ufl_shape[0]
    shear_scale = 2 if engineering_shear else 1
    if dim == 2:
        return ufl.as_vector(
            (tensor[0, 0], tensor[1, 1], shear_scale * tensor[0, 1])
        )
    if dim == 3:
        return ufl.as_vector(
            (
                tensor[0, 0],
                tensor[1, 1],
                tensor[2, 2],
                shear_scale * tensor[0, 1],
                shear_scale * tensor[0, 2],
                shear_scale * tensor[1, 2],
            )
        )
    raise ValueError("Voigt conversion supports only two- and three-dimensional tensors.")


def voigt_to_tensor(voigt, dim: int, *, engineering_shear: bool = False):
    r"""Return the symmetric tensor associated with a Voigt vector.

    The input component order is ``[xx, yy, xy]`` in 2-D and
    ``[xx, yy, zz, xy, xz, yz]`` in 3-D. Set ``engineering_shear`` to
    ``True`` when the input stores engineering shear entries, which are divided
    by two before constructing the tensor.
    """
    shear_scale = 0.5 if engineering_shear else 1
    if dim == 2:
        return ufl.as_matrix(
            ((voigt[0], shear_scale * voigt[2]),
             (shear_scale * voigt[2], voigt[1]))
        )
    if dim == 3:
        return ufl.as_matrix(
            (
                (voigt[0], shear_scale * voigt[3], shear_scale * voigt[4]),
                (shear_scale * voigt[3], voigt[1], shear_scale * voigt[5]),
                (shear_scale * voigt[4], shear_scale * voigt[5], voigt[2]),
            )
        )
    raise ValueError("Voigt conversion supports only two- and three-dimensional tensors.")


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

    eps_voigt = tensor_to_voigt(epsilon, engineering_shear=True)
    C_ufl = C if hasattr(C, "ufl_shape") else ufl.as_matrix(C)
    sigma_voigt = ufl.dot(
        C_ufl,
        eps_voigt,
    )
    return voigt_to_tensor(sigma_voigt, dim)
