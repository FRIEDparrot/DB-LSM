from firedrake import (
    dx, inner, dot, Function, sym, grad, nabla_grad,
    div, nabla_div, Argument, MeshGeometry, FunctionSpace,
)
import firedrake as fd
from typing import Any
from .material import MaterialProperty

def strain_energy(C, u, v):
    r"""
    Calculate the bilinear form for strain energy density in linear elasticity.

    Often used as variable to minimize the total potential energy of in topology optimization.
    
    This implements the left side of the virtual work equation:
    \int_D C_{ijkl} \varepsilon_{ij}(u) \varepsilon_{kl}(v) d\Omega
    
    Using the voigt notation, this simplified to : 
        C_ij * \epsilon_i(u) * \varepsilon_j(v)
    
    \int_D \varepsilon(u) : C : \varepsilon(v) d\Omega  

    Parameters:
    C : Tensor
        4th-order stiffness tensor of the material.
    u : Function
        Displacement field (trial function).
    v : Function
        Test function.
    This function satisfies both 4-order notation and voigt notation.
    
    Returns:
    Form
        Bilinear form for strain energy.
    """
    epsilon_u = strain(u)
    epsilon_v = strain(v)
    return inner(epsilon_u, dot(C , epsilon_v)) * dx

def strain(u: Function):
    r"""
    Calculate the strain tensor from the displacement field.

    Parameters:
    u : Function
        Displacement field.
    
    Equation:
    \varepsilon(u) = \frac{1}{2}(\nabla u + (\nabla u)^T) 
    
    Note: use nabla_grad for vector functions 
    
    Returns:
    Tensor
        Strain tensor.
    """
    return sym(nabla_grad(u))

def stress(mu: float, lmbda: float, u: Function):
    r"""
    Calculate the stress tensor from the strain tensor using Hooke's law for isotropic materials.

    Parameters:
    mu : float
        Shear modulus (Lamé's second parameter).
    lmbda : float
        First Lamé parameter.
    epsilon : Function
        Strain tensor.
    
    Equation:
    \sigma = 2\mu \varepsilon + \lambda tr(\varepsilon)I

    Returns:
    Tensor
        Stress tensor.
    """
    dim = u.ufl_shape[0]
    sigma = lmbda * fd.div(u) * fd.Identity(dim) + 2.0 * mu * strain(u)
    return sigma

def deviatoric_stress(sigma: Function):
    r"""
    Calculate the deviatoric part of the stress tensor.

    Parameters:
    sigma : Function
        Stress tensor.
    
    Equation:
    s = \sigma - \frac{1}{3}tr(\sigma)I

    Returns:
    Tensor
        Deviatoric stress tensor.
    """
    dim = sigma.ufl_shape[0]
    identity = fd.Identity(dim)
    deviatoric_sigma = sigma -  fd.tr(sigma) / 3 * identity
    return deviatoric_sigma

def mises_stress(sigma: Function):
    r"""
    Calculate the von Mises stress from the stress tensor.

    Parameters:
    sigma : Function
        Stress tensor.
    
    Equation:
    \sigma_{vm} = \sqrt{\frac{3}{2} s : s} 

    Returns:
    Function
        Von Mises stress.
    """
    s = deviatoric_stress(sigma)
    sigma_vm = fd.sqrt(3.0 / 2.0 * inner(s, s))
    return sigma_vm


def mises_strain(epsilon: Function):
    r"""
    Calculate the von Mises strain from the strain tensor.
    Parameters:
    epsilon : Function
        Strain tensor.
    Equation:
    \varepsilon_{vm} = \sqrt{\frac{2}{3} e : e} 
    Returns:
    Function
        Von Mises strain.
    """
    dim = epsilon.ufl_shape[0]
    identity = fd.Identity(dim)
    e = epsilon - fd.tr(epsilon) / 3 * identity
    epsilon_vm = fd.sqrt(2.0 / 3.0 * inner(e, e))
    return epsilon_vm 
