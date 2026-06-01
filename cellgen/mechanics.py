from typing_extensions import Any
from ufl import (
    dx, inner, sym, nabla_grad,
    div, Identity, tr, sqrt,
)
import ufl
from dolfinx import fem
import numpy as np

# =============== BASIC  FUNCTIONS ===================== 
# basic mechanics functions for linear elasticity
# NOTE: here we use `mu` as first parameter and `lmbda` as second parameter,
#      This is through the whole project
#
# ============================================================


def strain(u):
    r"""Calculate the strain tensor from the displacement field.
    
    The strain tensor is computed using the symmetric gradient of the displacement field.
    
    .. math::
        \varepsilon(u) = \frac{1}{2}(\nabla u + (\nabla u)^T)
    
    .. note::
        Use nabla_grad for vector functions in UFL.
    
    :param u: Displacement field.
    :type u: ufl.Coefficient
    :return: Strain tensor.
    :rtype: ufl.Tensor
    """
    return sym(nabla_grad(u))

def unit_strain_tensors(dim=3):
    """
    Return list of numpy arrays representing the basis of unit strain tensors.
    
    For dim=2: 3 tensors (2x2 each)
    For dim=3: 6 tensors (3x3 each)
    """
    assert dim in (2, 3)
    
    basis = []
    
    # Normal strains: diagonal = 1
    for i in range(dim):
        E = [[0.0]*dim for _ in range(dim)]
        E[i][i] = 1.0
        basis.append(E)
    
    # Shear strains: symmetric off-diagonal = 0.5
    for i in range(dim):
        for j in range(i + 1, dim):
            E = [[0.0]*dim for _ in range(dim)]
            E[i][j] = 0.5
            E[j][i] = 0.5
            basis.append(E)
    
    return basis

def stress_u(mu: Any, lmbda: Any, u: fem.Function):
    r"""Calculate the stress tensor from the displacement field using Hooke's law.
    
    The stress tensor is computed from the displacement field using the constitutive
    relation for linear isotropic elasticity.
    
    .. math::
        \sigma = 2\mu \varepsilon(u) + \lambda \text{tr}(\varepsilon(u))I
    
    :param mu: Shear modulus (Lamé's second parameter).
    :type mu: float
    :param lmbda: First Lamé parameter.
    :type lmbda: float
    :param u: Displacement field.
    :type u: ufl.Coefficient
    :return: Stress tensor.
    :rtype: ufl.Tensor
    """
    dim = u.ufl_shape[0]
    sigma = lmbda * div(u) * Identity(dim) + 2.0 * mu * strain(u)
    return sigma

def stress_e(mu: Any, lmbda: Any, epsilon: fem.Function):
    r"""Calculate the stress tensor from the strain tensor using Hooke's law.

    The stress tensor is computed from the strain tensor using the constitutive
    relation for linear isotropic elasticity.
    
    .. math::
        \sigma = 2\mu \varepsilon + \lambda \text{tr}(\varepsilon)I
    
    :param mu: Shear modulus (Lamé's second parameter).
    :param lmbda: First Lamé parameter.
    :param epsilon: Strain tensor.
    :return: Stress tensor.
    :rtype: ufl.Tensor
    """
    dim = epsilon.ufl_shape[0]
    sigma = lmbda * tr(epsilon) * Identity(dim) + 2.0 * mu * epsilon
    return sigma
    

def strain_energy_density(mu, lmbda, u, v) -> fem.Expression:
    r"""Calculate the strain energy density for linear elasticity.
    
    This implements the strain energy density equation as a bilinear form.
    
    .. math::
        W = \frac{1}{2} \varepsilon : \mathbb{C} : \varepsilon = \frac{1}{2} \sigma : \varepsilon
    
    :param mu: Shear modulus (Lamé's second parameter).
    :type mu: float
    :param lmbda: First Lamé parameter.
    :type lmbda: float
    :param u: Displacement field (trial function).
    :type u: ufl.Coefficient
    :param v: Test function.
    :type v: ufl.Argument
    :return: Strain energy density expression.
    :rtype: ufl.core.expr.Expr
    """
    epsilon_u = strain(u)
    epsilon_v = strain(v)
    sigma_u = 2 * mu * epsilon_u + lmbda * tr(epsilon_u) * Identity(len(u)) 
    W = 0.5 * inner(sigma_u, epsilon_v)
    return W

def strain_energy(mu, lmbda, u, v) -> ufl.Form:
    r"""Return the bilinear form for strain energy in linear elasticity.
    
    This implements the left side of the virtual work equation used in FEM formulation.
    
    .. math::
        J(u, v) = \int_\Omega \mathbb{C}_{ijkl} \varepsilon_{ij}(u) \varepsilon_{kl}(v) \, d\Omega
                = \int_\Omega \sigma(u) : \varepsilon(v) \, d\Omega
    
    where the weak form equation is:
    
    .. math::
        a(u, v) = J(u, v) = L(f, v)
    
    .. note::
        The actual strain energy functional is:
        
        .. math::
            E = \frac{1}{2} J(u, u)
    
    :param mu: Shear modulus (Lamé's second parameter).
    :type mu: float
    :param lmbda: First Lamé parameter.
    :type lmbda: float
    :param u: Displacement field (trial function).
    :type u: ufl.Argument
    :param v: Test function.
    :type v: ufl.Argument
    :return: Bilinear form for strain energy.
    :rtype: ufl.Form
    """
    epsilon_u = strain(u)
    epsilon_v = strain(v)
    sigma_u = 2 * mu * epsilon_u + lmbda * tr(epsilon_u) * Identity(len(u)) 
    J = inner(sigma_u, epsilon_v) * dx
    return J

# ============== DERIVED  FUNCTIONS ===================== 
# derived mechanics functions for advanced analysis
# ======================================================= 

def deviatoric_stress(sigma):
    r"""Calculate the deviatoric part of the stress tensor.
    
    The deviatoric stress is the stress tensor minus its hydrostatic (volumetric) component.
    
    .. math::
        \mathbf{s} = \sigma - \frac{1}{3}\text{tr}(\sigma)\mathbf{I}
    
    :param sigma: Stress tensor.
    :type sigma: ufl.Tensor
    :return: Deviatoric stress tensor.
    :rtype: ufl.Tensor
    """
    dim = sigma.ufl_shape[0]
    identity = Identity(dim)
    deviatoric_sigma = sigma -  tr(sigma) / 3 * identity
    return deviatoric_sigma

def mises_stress(sigma):
    r"""Calculate the von Mises stress from the stress tensor.
    
    The von Mises stress is a scalar measure of stress used in yield criteria.
    
    .. math::
        \sigma_{vm} = \sqrt{\frac{3}{2} \mathbf{s} : \mathbf{s}}
    
    where :math:`\mathbf{s}` is the deviatoric stress tensor.
    
    :param sigma: Stress tensor.
    :type sigma: ufl.Tensor
    :return: Von Mises stress (scalar).
    :rtype: ufl.core.expr.Expr
    """
    s = deviatoric_stress(sigma)
    sigma_vm = sqrt(3.0 / 2.0 * inner(s, s))
    return sigma_vm

def mises_strain(epsilon):
    r"""Calculate the von Mises strain from the strain tensor.
    
    The von Mises strain is the deviatoric strain magnitude, analogous to von Mises stress.
    
    .. math::
        \varepsilon_{vm} = \sqrt{\frac{2}{3} \mathbf{e} : \mathbf{e}}
    
    where :math:`\mathbf{e}` is the deviatoric strain tensor.
    
    :param epsilon: Strain tensor.
    :type epsilon: ufl.Tensor
    :return: Von Mises strain (scalar).
    :rtype: ufl.core.expr.Expr
    """
    dim = epsilon.ufl_shape[0]
    identity = Identity(dim)
    e = epsilon - tr(epsilon) / 3 * identity
    epsilon_vm = sqrt(2.0 / 3.0 * inner(e, e))
    return epsilon_vm

def effective_stress_u(mu: Any, lmbda: Any, u: fem.Function, rho: fem.Function, rho_min=1e-3):
    r"""
    Compute the effective stress tensor for a material with density rho.
    
    .. math ::
        \sigma_{eff} = \max(\rho, \rho_{min}) * (2\mu \varepsilon(u) + \lambda \text{tr}(\varepsilon(u))I)

    :param mu:
    :param lmbda:
    :param rho: Function | Expression of density,
    :param u: displacement function.
    :param rho_min: minimum density to avoid singularity in void region.
    :return:
    """
    epsilon_u = strain(u)
    sigma_u = 2 * mu * epsilon_u + lmbda * tr(epsilon_u) * Identity(len(u))
    sigma_eff = ufl.max_value(rho_min, rho) * sigma_u
    return sigma_eff

def effective_stress_e(
    mu: Any,
    lmbda: Any,
    rho: fem.Function,
    epsilon: fem.Function,
):
    r"""
    Compute the effective stress tensor for a material with density rho.

    .. math ::
        \sigma_{eff} = \max(\rho, \rho_{min}) * (2\mu \varepsilon + \lambda \text{tr}(\varepsilon)I)

    :param mu:
    :param lmbda:
    :param rho: Function | Expression of density,
    :param epsilon: strain function.
    :return:
    """
    rho_min = 1e-5
    sigma_e = 2 * mu * epsilon + lmbda * tr(epsilon) * Identity(len(epsilon))
    sigma_eff = ufl.max_value(rho, rho_min) * sigma_e
    return sigma_eff

def effective_strain_energy(
    mu, lmbda, rho,
    u:fem.Function,
    v:fem.Function
) -> ufl.Form:
    r"""
    Compute the bilinear strain energy objective function. 
    (on the region where phi > 0)

    .. math::
        J = \int_{\Omega} \rho(x) * \sigma(u) : \epsilon(u)   d\Omega

    Caution : It's often only used for compute rho * mat.mu * mat.lmbda 
        
    :param mu: Shear modulus (Lamé's second parameter).
    :param lmbda: First Lamé parameter.
    :param rho: Function | Expression of density, typically obtained from level-set function via Heaviside function.
    :param u: Displacement field.
    :param v: often use the same as `u`.
    :param h: Smoothing parameter for Heaviside function.
    
    :return: Strain energy functional.
    """
    rho_new = ufl.max_value(rho, 1e-5)  # avoid zero density for numerical stability
    epsilon_v = strain(v)
    sigma_u = effective_stress_u(mu, lmbda, u=u, rho=rho_new)
    W = inner(sigma_u, epsilon_v) * dx
    return W 

def lame_params(E: float, nu: float):
    r"""
    Compute Lamé parameters from Young's modulus and Poisson's ratio.

    .. math::
        \lambda = \frac{E \nu}{(1 + \nu)(1 - 2\nu)} \\
        \mu = \frac{E}{2(1 + \nu)}
    """
    mu = E / (2 * (1 + nu))
    lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
    return mu, lmbda 

def effective_lame_params(
        E: float, nu: float, rho: np.ndarray, penalty: float = 3.5,
        rho_min: float = 1e-3, rho_max: float = 1.0):
    r"""
    Compute Lamé parameters.

    .. math::
        E_{eff} = E * (\rho_{min} + (\rho_{max} - \rho_{min}) * \rho^{penalty}) \\
        mu_{eff} = \frac{E_{eff}}{2(1 + \nu)}
    """
    E_eff = E * (rho_min + (rho_max - rho_min) * rho ** penalty)
    mu = E_eff / (2 * (1 + nu))
    lmbda = E_eff * nu / ((1 + nu) * (1 - 2 * nu))
    return mu, lmbda 