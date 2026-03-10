from dolfinx import fem
import ufl
from dolfinx.fem.petsc import (
    assemble_matrix,
    assemble_vector,
    apply_lifting,
    set_bc
)
from petsc4py import PETSc

from cellgen.utils import solve_linear_problem


class HelmholtzFilter:
    r"""Helmholtz filter for smoothing scalar fields.

    This filter applies the Helmholtz equation to smooth a given scalar field.
    It is commonly used in computational fluid dynamics and other numerical
    simulations to reduce noise and improve the quality of the data.

    ..math::
        -R^{2} \Delta \tilde{\phi} + \tilde{\phi} = \phi \qquad \text{in } \Omega 
        \nabla \tilde{\phi} \cdot  \vec{n} = 0 \qquad  \text{on } \partial \Omega 
        
    :argument:
        bcs (list[fem.DirichletBC]): A list of Dirichlet boundary conditions to be applied to the problem.
        hmin (float): The minimum mesh size used to compute the filter radius.
        alpha (float): The smoothing parameter that controls the extent of smoothing.
                       Higher values result in more smoothing.
        This often use alpha=1.0-3.0, higher values result in more smoothing.
            we suggest using 1.0 for smooth filtering.
    """

    def __init__(self,
                 V: fem.FunctionSpace,
                 bcs: list[fem.DirichletBC],
                 h_min: float,
                 alpha: float=1.0):
        self.V = V
        self.alpha = alpha
        self.R = self.alpha * h_min
        self.bcs = bcs

    def apply(self, phi: fem.Function) -> fem.Function:
        """
        Applies the Helmholtz filter to the given scalar field.
        
        For sdf and phi, The Helmholtz filter is linear and symmetric,
            so it can work regardless of the sign of the field. 
            
        Args:
            phi (fem.Function): The scalar field to be smoothed.

        """
        V = self.V
        phi_tilde = ufl.TrialFunction(V)
        psi = ufl.TestFunction(V)
        a = (self.R ** 2 * ufl.inner(ufl.grad(phi_tilde), ufl.grad(psi)) + ufl.inner(phi_tilde, psi)) * ufl.dx
        L = ufl.inner(phi, psi) * ufl.dx

        phi_smooth = fem.Function(V)
        solve_linear_problem(a, L, phi_smooth, bcs=self.bcs)
        return phi_smooth
        