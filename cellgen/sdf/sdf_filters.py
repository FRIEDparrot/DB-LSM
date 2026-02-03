from dolfinx import fem
import numpy as np
import ufl
from dolfinx.fem.petsc import LinearProblem

class HelmholtzFilter:
    """Helmoltz filter for smoothing scalar fields.

    This filter applies the Helmoltz equation to smooth a given scalar field.
    It is commonly used in computational fluid dynamics and other numerical
    simulations to reduce noise and improve the quality of the data.

    ..math::
        -R^{2} \Delta \tilde{\phi} + \tilde{\phi} = \phi \qquad \text{in } \Omega 
        \nabla \tilde{\phi} \cdot  \vec{n} = 0 \qquad  \text{on } \partial \Omega 
        
    Attributes:
        alpha (float): The smoothing parameter that controls the extent of smoothing.
                       Higher values result in more smoothing.
    """

    def __init__(self, alpha: float=1.0):
        """
        Initializes the HelmoltzFilter with a specified smoothing parameter.

        Args:
            alpha (float): The smoothing parameter. 
            
            This often use alpha=1.0-3.0, higher values result in more smoothing. 
            we suggest using 1.0 for smooth filtering.
        """
        self.alpha = alpha
        
    def apply(self, phi: fem.Function, hmin:float) -> fem.Function:
        """
        Applies the Helmoltz filter to the given scalar field.
        
        For sdf and phi, The Helmoltz filter is linear and symmetric, 
            so it can work regardless of the sign of the field. 
            
        Args:
            phi (fem.Function): The scalar field to be smoothed.
            hmin (float): The minimum mesh size used to compute the filter radius.
        """
        R = self.alpha * hmin 
        V = phi.function_space
        phi_tilde = ufl.TrialFunction(V)
        psi = ufl.TestFunction(V) 
        a = (R**2 * ufl.inner(ufl.grad(phi_tilde), ufl.grad(psi)) + ufl.inner(phi_tilde, psi)) * ufl.dx 
        L = ufl.inner(phi, psi) * ufl.dx
        problem = LinearProblem(a, L, bcs=[], petsc_options={"ksp_type": "cg", "pc_type": "ilu"}) 
        phi_smooth = problem.solve()
        return phi_smooth
        