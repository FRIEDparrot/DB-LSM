import warnings

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
from cellgen.utils import element_volumes

"""
interface of LSM to the Density-based method 

Including convert a level-set function to a density function.
"""
type ForwardCastResult = tuple[fem.Function, fem.Function, dict | None]

def rho_from_phi(
    values: np.ndarray,
    alpha: float,
    V_f: float,
    beta: float=8.0,
    rho_min: float=1e-3,
    rho_max: float=1.0,
) -> np.ndarray:
    r"""
    Map the level-set to a density value.
    Level set should in  range (-1, 1)

    .. math::
        \mathcal{H} (\phi,\alpha, \beta, \gamma) =  \max \left(\alpha\frac{1}{1 + \gamma e^{-\beta \phi}} , \rho_{\min} \right)

        \gamma  =  \frac{\alpha}{V_{f}} - 1   \qquad V_{f} < \alpha \leq 1

    :param values: level-set value
    :param alpha: scale parameter, maximum 1 to map level-set field to density
    :param V_f: Volume fraction for the design, should be less than alpha
    :param beta: sharpness parameter, use 25 as default value (can increase beta during optimization)
    :param rho_min:
    :param rho_max:
    :return:
    """
    # assert alpha > V_f, "Alpha must be greater than the target volume fraction."
    gamma =  alpha / V_f - 1.0
    exp_arg = np.clip(-beta * values, -50.0, 50.0)
    rho = alpha / (1.0 + gamma * np.exp(exp_arg))
    return np.clip(rho, rho_min, rho_max)

def rho_from_phi_drv(
    values: np.ndarray,
    alpha: float,
    V_f: float,
    beta: float=10,
    clip: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    r"""
    return both rho and drho/dphi (must be consistent with rho_from_phi)

    .. math::
        \mathcal{H} (\phi,\alpha, \beta, \gamma) =  \alpha\frac{1}{1 + \gamma e^{-\beta \phi}} \\
        \frac{ \partial \mathcal{H}  }{ \partial \phi } =  \frac{\alpha \beta \gamma  e^{-\beta \phi}}{(1 + \gamma e^{- \beta \phi})^{2}}

    :param values:
    :param alpha:
    :param V_f:
    :param beta:
    :param rho_min:
    :param rho_max:
    :param clip: clip the level-set value to avoid extreme values for better numerical stability, should be less than 0.5 (since level-set is in range (-1, 1))
    :return:
    """
    gamma = alpha / V_f - 1.0
    exp_term = np.exp(np.clip(-beta * values, -50.0, 50.0))

    phi_min = phi_from_rho(alpha* clip, alpha, V_f, beta)
    phi_max = phi_from_rho(alpha* (1 - clip), alpha, V_f, beta)
    phi_clip = np.clip(values, phi_min, phi_max)

    # the computation of drho_dphi is not let drho_dphi vanish
    rho_res = alpha / (1.0 + gamma * exp_term)
    drho_dphi = alpha * beta * gamma * np.exp(-beta * phi_clip) / (1.0 + gamma * np.exp(-beta * phi_clip)) ** 2
    return rho_res, drho_dphi

def phi_from_rho(
    rho: np.ndarray|float,
    alpha: float,
    V_f: float,
    beta: float=10,
) -> np.ndarray:
    r"""
    Map the density value to level-set value. result Level set range is in (-1, 1)

    NOTE: this function is only used for get limits (since we never map back)

    .. math::
        \phi = - \frac{1}{\beta} \ln \left(\frac{\alpha - \rho }{\rho \cdot \gamma}\right) \\
    :param rho: density value
    :param alpha: scale parameter, maximum 1 to map level-set field to density
    :param beta: sharpness parameter, use 25 as default value (can increase beta during optimization)
    :param V_f: target volume fraction for the design, should be less than alpha
    """
    assert alpha > V_f, "Alpha must be greater than the target volume fraction."
    gamma = alpha / V_f - 1.0
    exp_arg = (alpha - rho) / (rho * gamma)
    phi = - 1.0 / beta * np.log(exp_arg)
    return np.clip(phi, -1.0, 1.0)

def level_set_to_density(
    phi: fem.Function,
    V_rho: fem.FunctionSpace,
    vol_frac: float,
    rho_min: float = 1e-3,
    rho_max: float = 1.0,
    beta=10,
    tol: float = 1e-5,
    elem_mask: np.ndarray | None=None,
) -> ForwardCastResult:
    r"""
    Convert level-set function to density function space, and compute the derivative of density w.r.t. level-set for sensitivity analysis

    The mapping is based on a smooth Heaviside function with a scale parameter alpha and sharpness parameter beta.
    We step_forward for alpha to match the target volume fraction, which can be done efficiently with bisection or bounded minimization.

    .. math::

        \begin{aligned}
        &  \rho =   \mathcal{H} (\phi,\alpha, \beta, \gamma) =  \max \left(\alpha\frac{1}{1 + \gamma e^{-\beta \phi}} , \rho_{\min} \right) \qquad\qquad \\
        &  \gamma  =  \frac{\alpha}{V_{f}} - 1   \\
        &  V_{f} < \alpha \leq 1 \\
        \end{aligned}

    where:

    .. math::

        \alpha = \begin{cases}
        \alpha_{0}  & \text{s.t.} \int_{\Omega}  \mathcal{H} (\phi, \alpha_{0}, \beta, \gamma) d \Omega = \int_{\Omega} V_{f} d \Omega  &  V_{\phi, 0} > V_{f,0}  \\
        1  &   &  V_{\phi, 0} \leq V_{f, 0}
        \end{cases}

    and

    .. math::

        V_{\phi, 0} = \int_{\Omega} \mathcal{H} \left(1, \beta, \frac{1 - V_{f}}{V_{f}}\right) d \Omega  \qquad  V_{f, 0} = \int_{\Omega} V_{f} d\Omega

    :param phi:
    :param V_rho:
    :param vol_frac:
    :param rho_min:
    :param rho_max:
    :param beta:
    :param tol:
    :param elem_mask:
    :return:
        rho : density function in V_rho space
        drho_dphi : derivative of density w.r.t. level-set function.
        meta : dict containing alpha, beta, method used for solving alpha
    """
    assert 0 <= vol_frac <= 1, "Volume fraction must be between 0 and 1."
    msh = phi.function_space.mesh
    vols = element_volumes(msh)
    elem_mask = elem_mask if elem_mask is not None else np.ones_like(vols, dtype=bool)
    vols_design = vols[elem_mask]
    total_volume = np.sum(vols_design)

    phi_dg0 = fem.Function(V_rho)
    phi_dg0.interpolate(phi)
    phi_dg0.x.scatter_forward()
    phi_cells = phi_dg0.x.array
    if np.max(np.abs(phi_cells)) > 1.1:
        warnings.warn(
            "Level-set function values exceed the expected range of (-1, 1). "
            "Consider calling `normalize_levelset` first."
        )
    phi_design = phi_cells[elem_mask]
    rho = fem.Function(V_rho)

    upb = rho_max
    lob = min(upb - 1e-8, vol_frac + 5e-2)   # +0.05  for margin delta

    def rho_from_alpha(x: float) -> np.ndarray:
        return rho_from_phi(
            phi_design, V_f=vol_frac, alpha=x, beta=beta, rho_min=rho_min, rho_max=rho_max
        )

    def vfrac_from_alpha(x: float) -> float:
        return np.dot(rho_from_alpha(x), vols_design) / total_volume

    V_phi = vfrac_from_alpha(upb)
    if V_phi <= vol_frac:
        alpha = upb
        method = "alpha=upb-branch"
    else:
        # directly apply bisection to find alpha,
        # since the function is monotone in the range of interest (alpha > V_f + \delta)
        f_lo = vfrac_from_alpha(lob) - vol_frac
        f_hi = V_phi - vol_frac
        if f_lo * f_hi >= 0:
            alpha = lob
            method = "alpha=lob-branch"
        else:
            alpha = 0.5 * (lob + upb)
            a, b = lob, upb
            for _ in range(80):
                f_mid = vfrac_from_alpha(alpha) - vol_frac
                if abs(f_mid) <= tol or (b - a) <= tol:
                    break
                if f_mid * f_lo < 0:
                    b = alpha
                else:
                    a = alpha
                alpha = 0.5 * (a + b)
            method = "bisection"

    rho_design, drho_dphi_design = rho_from_phi_drv(
        phi_design, V_f=vol_frac, alpha=alpha, beta=beta,
    )
    rho.x.array[:] = np.where(phi_dg0.x.array >= 0.0, rho_max, rho_min)
    rho.x.array[elem_mask] = rho_design
    rho.x.scatter_forward()
    drho_dphi = fem.Function(V_rho)
    drho_dphi.x.array[:] = 0
    drho_dphi.x.array[elem_mask] = drho_dphi_design
    drho_dphi.x.scatter_forward()

    meta = {
        "alpha": float(alpha),
        "beta": float(beta),
        "method": method,
        "volume_fraction_phi": float(np.dot(rho_design, vols_design) / total_volume),
    }
    return rho, drho_dphi, meta

# ============== Deprecated =======================
# This function is never in use since we never need to convert density back to level-set
# =================================================
def density_to_level_set(
    rho: fem.Function,
    V_phi: fem.FunctionSpace,
    vol_frac: float,
    beta: float=10.0,
):
    r"""
    Convert density function to level-set function space
        Now only preserve the sign of phi (do initialize and normalize outside)

    .. math::
        \phi = - \frac{1}{\beta} \ln \left(\frac{\alpha - \rho }{\rho \cdot \gamma}\right) \qquad  \alpha = 1

    :param rho: density function, typically defined on DG0 space
    :param V_phi: target function space, typically a CG1 function space
    :param vol_frac: target volume fraction for the design
    :param beta: sharpness parameter for the density mapping, should be the same as the one used in level_set_to_density
    :return:
    """
    V_rho = rho.function_space

    phi_cells = phi_from_rho(
        rho.x.array,
        alpha=1.0,
        V_f=vol_frac,
        beta=beta,
    )
    phi_dg0 = fem.Function(V_rho)
    phi_dg0.x.array[:] = phi_cells
    phi_dg0.x.scatter_forward()

    # Use L2 projection for better accuracy for casting to a higher order function space
    u = ufl.TrialFunction(V_phi)
    v = ufl.TestFunction(V_phi)
    a = ufl.inner(u, v) * ufl.dx
    L = ufl.inner(phi_dg0, v) * ufl.dx
    problem = LinearProblem(a, L, petsc_options_prefix="density_to_level_set_")
    phi = problem.solve()
    phi.x.scatter_forward()
    return phi
