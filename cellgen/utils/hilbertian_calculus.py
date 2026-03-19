from typing import Any
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
import ufl

def Hilbertian_product(a, u, w) -> Any:
    r"""
    The product in Hilbertian space H^1 (D) is defined as:

        For  :math:`a \in \mathbb{R}^{+}`, the product on :math:`H^1(D)` is

        .. math::

            (u, w)_{H^{1}} = \int_{D} a \nabla u \cdot \nabla w + u w \, dx

    :param a: UFL Coefficient, Positive scalar diffusion/regularization parameter
    :param u: UFL expression First argument.
    :param w: UFL expression Second argument.
    :return:
    """
    product_expr = (a * ufl.inner(ufl.grad(u), ufl.grad(w)) + ufl.inner(u, w)) * ufl.dx
    return product_expr

def Hilbertian_norm(a, u: fem.Function) -> float:
    r"""
    The norm associated with the Hilbertian product defined above is:

    .. math::

        \lVert u \rVert_{H^1} = \sqrt{(u, u)_{H^1}}

    :param a:
    :param u:
    :return:
    """
    expr = Hilbertian_product(a, u, u)
    integral = fem.assemble_scalar(fem.form(expr))
    return ufl.sqrt(integral)
