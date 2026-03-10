from typing import Any
from dolfinx import fem
import numpy as np
import ufl

def Hilbertian_product(a, u, w) -> Any:
    """
    The product in Hilbertian space H^1 (D) is defined as:

        For  a \in R^{*+, we define the product on H^1 (D):
            (u, w)_{H^{1}} = \int_{D} a \nabla u \cdot  \nabla w + u w

    :param a: UFL Coefficient, Positive scalar diffusion/regularisation parameter
    :param u: UFL expression First argument.
    :param w: UFL expression Second argument.
    :return:
    """
    product_expr = (a * ufl.dot(ufl.grad(u), ufl.grad(w)) + ufl.inner(u, w)) * ufl.dx
    return product_expr

def Hilbertian_norm(a, u) -> float:
    """
    The norm associated with the Hilbertian product defined above is:
        ||u||_{H^1} = sqrt((u, u)_{H^1})
    :param a:
    :param u:
    :return:
    """
    expr = np.sqrt(Hilbertian_product(a, u, u))
    return fem.assemble_scalar(fem.form(expr))
