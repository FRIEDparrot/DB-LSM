from dolfinx import fem
import ufl

from cellgen.utils.fast_linear_solver import solve_linear_problem

def solve_l2_projection(
        phi: fem.Function,
        V1: fem.FunctionSpace,
    ) -> fem.Function:
    r"""
    Solve the L2 projection problem to project the level-set function from V0 to V1.
    This is useful for re-initializing the level-set function to be a signed distance function.
    and also for normalizing the level-set function to be in the range of (-1, 1) for better density mapping.

    The L2 projection problem is defined as:
        Find :math:`\phi_{proj}` in V1 such that

    .. math::
        \underbrace{ \int \phi_{proj} v d \Omega }_{ CG_{1} \times  CG_{1} } = \underbrace{ \int \phi v d\Omega  }_{ DG_{0} \times  CG_{1} } \qquad  \forall v \in  V_{1}

    :param phi: the level-set function to be projected, defined often in V0
    :param V1: the function space of the input level-set function
    :return:
    """
    u = ufl.TrialFunction(V1)
    v = ufl.TestFunction(V1)
    a = ufl.inner(u, v) * ufl.dx
    L = ufl.inner(phi, v) * ufl.dx

    u_sol = fem.Function(V1)
    solve_linear_problem(a, L, u_sol, bcs=[])
    return u_sol