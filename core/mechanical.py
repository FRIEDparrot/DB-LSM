from ufl import (
    dx, inner, dot, sym, nabla_div, nabla_grad,
    div, Identity, tr, sqrt, grad, action,
)

def strain_energy(mu, lmbda, u, v):
    r"""
    Calculate the bilinear form for strain energy density in linear elasticity.
    
    This is also the compliance in topology optimization.
    
    This implements the left side of the virtual work equation:
    \int_D C_{ijkl} \varepsilon_{ij}(u) \varepsilon_{kl}(v) d\Omega
    
    Using the voigt notation, this simplified to : 
        J = C_ij * \epsilon_i(u) * \varepsilon_j(v)
          = \sigma_i(u) * \varepsilon_i(v)
        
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
    sigma_u = 2 * mu * epsilon_u + lmbda * tr(epsilon_u) * Identity(len(u)) 
    return 0.5 * inner(sigma_u, epsilon_v) * dx

def strain_energy_density(mu, lmbda, u):
    r"""
    Calculate the strain energy density for linear elasticity.
    
    This implements the strain energy density equation:
    W = 0.5 * \varepsilon : C : \varepsilon
      = 0.5 * \sigma : \varepsilon

    Parameters:
    mu : float
        Shear modulus (Lamé's second parameter).
    lmbda : float
        First Lamé parameter.
    u : Function
        Displacement field.
    
    Returns:
    Function
        Strain energy density.
    """
    epsilon_u = strain(u)
    sigma_u = 2 * mu * epsilon_u + lmbda * tr(epsilon_u) * Identity(len(u)) 
    W = 0.5 * inner(sigma_u, epsilon_u)
    return W

def strain(u):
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

def stress(mu: float, lmbda: float, u):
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
    sigma = lmbda * div(u) * Identity(dim) + 2.0 * mu * strain(u)
    return sigma

def deviatoric_stress(sigma):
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
    identity = Identity(dim)
    deviatoric_sigma = sigma -  tr(sigma) / 3 * identity
    return deviatoric_sigma

def mises_stress(sigma):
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
    sigma_vm = sqrt(3.0 / 2.0 * inner(s, s))
    return sigma_vm

def mises_strain(epsilon):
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
    identity = Identity(dim)
    e = epsilon - tr(epsilon) / 3 * identity
    epsilon_vm = sqrt(2.0 / 3.0 * inner(e, e))
    return epsilon_vm 
