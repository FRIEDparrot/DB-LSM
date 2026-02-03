from ufl import (
    dx, inner, dot, r, sym, nabla_div, nabla_grad,
    div, Identity, tr, sqrt, grad, action,
)
import ufl
import dolfinx as dfx
from dolfinx import fem
from cellgen.utils.integrate_functions import heaviside, heaviside_cubic
from tests.test3 import stress

# =============== BASIC  FUNCTIONS ===================== 
# basic mechanics functions for linear elasticity 
# ============================================================

def _lame_params(E:float, nu:float):
    r"""Calculate Lamé parameters from Young's modulus and Poisson's ratio.
    
    The Lamé parameters :math:`\lambda` and :math:`\mu` are computed using the following relations:
    
    .. math::
        \lambda = \frac{E \nu}{(1 + \nu)(1 - 2\nu)}
    
    .. math::
        \mu = \frac{E}{2(1 + \nu)}
    
    :param E: Young's modulus.
    :type E: float
    :param nu: Poisson's ratio.
    :type nu: float
    :return: Tuple of Lamé parameters (lambda, mu).
    :rtype: tuple
    """
    lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    return lmbda, mu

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

# def stressE_e(E:float, nu:float, epsilon):
#     r"""Calculate the stress tensor from the strain tensor using Hooke's law.
    
#     The stress tensor is computed from the strain tensor using the constitutive
#     relation for linear isotropic elasticity.
    
#     .. math::
#         \sigma = \frac{E}{1+\nu} \varepsilon + \frac{E\nu}{(1+\nu)(1-2\nu)} \text{tr}(\varepsilon)I
    
#     :param E: Young's modulus.
#     :type E: float
#     :param nu: Poisson's ratio.
#     :type nu: float
#     :param epsilon: Strain tensor.
#     :type epsilon: ufl.Tensor
#     :return: Stress tensor.
#     :rtype: ufl.Tensor
#     """
#     lmbda, mu = _lame_params(E, nu)
#     return stress_e(lmbda, mu, epsilon)
    
# def stressE_u(E:float, nu:float, u):
#     r"""Calculate the stress tensor from the displacement field using Hooke's law.
    
#     The stress tensor is computed from the displacement field using the constitutive
#     relation for linear isotropic elasticity.
    
#     .. math::
#         \sigma = \frac{E}{1+\nu} \varepsilon(u) + \frac{E\nu}{(1+\nu)(1-2\nu)} \text{tr}(\varepsilon(u))I
    
#     :param E: Young's modulus.
#     :type E: float
#     :param nu: Poisson's ratio.
#     :type nu: float
#     :param u: Displacement field.
#     :type u: ufl.Coefficient
#     :return: Stress tensor.
#     :rtype: ufl.Tensor
#     """
#     lmbda, mu = _lame_params(E, nu)
#     return stress_u(lmbda, mu, u)
    
def stress_u(lmbda: float, mu: float, u):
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

def stress_e(lmbda: float, mu: float, epsilon):
    r"""Calculate the stress tensor from the strain tensor using Hooke's law.
    
    The stress tensor is computed from the strain tensor using the constitutive
    relation for linear isotropic elasticity.
    
    .. math::
        \sigma = 2\mu \varepsilon + \lambda \text{tr}(\varepsilon)I
    
    :param mu: Shear modulus (Lamé's second parameter).
    :type mu: float
    :param lmbda: First Lamé parameter.
    :type lmbda: float
    :param epsilon: Strain tensor.
    :type epsilon: ufl.Tensor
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
    
def effective_stress_phi(
    mu, lmbda, 
    u: fem.Function, 
    phi: fem.Function, 
    Delta: float=1e-6):
    r"""
    Compute the effective stress tensor as an interpolated function.
    
    :param u_sol: Displacement solution.
    :param phi: Level set function.
    :param Delta: Smoothing parameter.
    :return: Stress tensor as a tensor function.
    """
    E_min = 1e-7
    E_ratio = E_min + heaviside_cubic(phi, Delta=Delta) * (1.0 - E_min)
    mu_eff = E_ratio * mu
    lmbda_eff = E_ratio * lmbda
    
    epsilon_u = strain(u)
    sigma_u = 2 * mu_eff * epsilon_u + lmbda_eff * ufl.tr(epsilon_u) * ufl.Identity(len(u))
    
    return sigma_u

def effective_strain_energy(
    mu, lmbda,
    phi:fem.Function,
    u:fem.Function,
    v:fem.Function,
    Delta:float=1e-6) -> ufl.Form:
    r"""
    Compute the bilinear strain energy objective function. 
    (on the region where phi > 0)
    
    J = \int_{\Omega} \sigma(u) : \epsilon(u) * H(\Phi(x)) d\Omega

    :param phi: Level set function.
    :param u: Displacement field.
    :param v: often use the same as `u`.
    :param h: Smoothing parameter for Heaviside function.
    
    :return: Strain energy functional.
    """
    epsilon_v = strain(v)
    sigma_u = effective_stress_phi(mu, lmbda, u, phi, Delta=Delta)
    W = inner(sigma_u, epsilon_v) * heaviside_cubic(phi, Delta=Delta) * dx
    return W 