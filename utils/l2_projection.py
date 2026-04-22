from petsc4py import PETSc
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, set_bc
from dolfinx import fem
import ufl

from cellgen.utils.fast_linear_solver import solve_linear_problem

def solve_l2_projection(
        phi: fem.Function,
        V1: fem.FunctionSpace,
    ) -> fem.Function:
    r"""
    Warning: Use CachedL2Projector instead of this function if you need to call L2 projection multiple times
        on the same mesh and function space, as it will be much faster after the first call.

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


class CachedL2Projector:
    """
    Pre-assembles the CG1 mass matrix and caches the LU-factored KSP solver.
    Only the RHS is re-assembled each call — O(N) instead of O(N^1.5+) per iteration.
    """
    def __init__(self, V1: fem.FunctionSpace):
        self.V1 = V1
        u = ufl.TrialFunction(V1)
        v = ufl.TestFunction(V1)
        a_form = fem.form(ufl.inner(u, v) * ufl.dx)
        self._L_v = v  # keep test function for RHS
        self._L_form_template = None  # set per-call

        # assemble mass matrix once
        self._A = assemble_matrix(a_form, bcs=[])
        self._A.assemble()

        # factor once
        self._ksp = PETSc.KSP().create(V1.mesh.comm)
        self._ksp.setOperators(self._A)
        self._ksp.setType(PETSc.KSP.Type.PREONLY)
        self._ksp.getPC().setType(PETSc.PC.Type.LU)
        self._ksp.setUp()   # factorization happens here

    def project(self, phi: fem.Function) -> fem.Function:
        v = ufl.TestFunction(self.V1)
        L_form = fem.form(ufl.inner(phi, v) * ufl.dx)
        b = assemble_vector(L_form)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

        u_sol = fem.Function(self.V1)
        self._ksp.solve(b, u_sol.x.petsc_vec)
        u_sol.x.scatter_forward()
        b.destroy()
        return u_sol

    def destroy(self):
        self._ksp.destroy()
        self._A.destroy()