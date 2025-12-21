from firedrake import (
    dx, inner, dot, Function, sym, grad
)
def get_strain_energy(C, epsilon_u, epsilon_v):
    """
    Calculate the bilinear form for strain energy density in linear elasticity.

    This implements the left side of the virtual work equation:
    \int_D C_{ijkl} \varepsilon_{ij}(u) \varepsilon_{kl}(v) d\Omega
    
    Using the voigt notation, this simplified to : 
        C_ij * \epsilon_i(u) * \varepsilon_j(v)
    
    \int_D \varepsilon(u) : C : \varepsilon(v) d\Omega  

    Parameters:
    C : Tensor
        4th-order stiffness tensor of the material.
    epsilon_u : Tensor
        Strain tensor for the trial function u.
    epsilon_v : Tensor
        Strain tensor for the test function v.

    This function satisfies both 4-order notation and voigt notation.
    
    Returns:
    Form
        Bilinear form for strain energy.
    """
    return inner(epsilon_u, dot(C , epsilon_v)) * dx


def get_strain(u: Function):
    """
    Calculate the strain tensor from the displacement field.

    Parameters:
    u : Function
        Displacement field.
    
    Equation:
    \varepsilon(u) = \frac{1}{2}(\nabla u + (\nabla u)^T) 
    
    Returns:
    Tensor
        Strain tensor.
    """
    return sym(grad(u))

