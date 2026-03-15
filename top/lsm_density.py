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

def _rho_from_phi(
    values: np.ndarray,
    alpha: float,
    V_f: float,
    beta: float=10,
    rho_min: float=1e-3,
    rho_max: float=1.0,
) -> np.ndarray:
    r"""
    Map the level-set to a density value.
    Level set should in  range (-1, 1)

    .. math::
        \mathcal{H} (\phi,\alpha, \beta, \gamma) =  \max \left(\alpha\frac{1}{1 + \gamma e^{-\beta \phi}} , \rho_{\min} \right)

        \gamma  =  \frac{\alpha}{V_{f}} - 1   \qquad V_{f} < \alpha \leq 1

    :param values:
    :param alpha: scale parameter, maximum 1 to map level-set field to density
    :param beta: sharpness parameter, use 25 as default value (can increase beta during optimization)
    :param rho_min:
    :param rho_max:
    :return:
    """
    assert alpha > V_f, "Alpha must be greater than the target volume fraction."
    gamma =  alpha / V_f - 1.0
    exp_arg = np.clip(-beta * values, -50.0, 50.0)
    rho = alpha / (1.0 + gamma * np.exp(exp_arg))
    return np.clip(rho, rho_min, rho_max)

def _phi_from_rho(
    rho: np.ndarray,
    alpha: float,
    V_f: float,
    beta: float=10,
) -> np.ndarray:
    r"""
    Map the density value to level-set value. result Level set range is in (-1, 1)

    ..math ::
        \phi = - \frac{1}{\beta} \ln \left(\frac{\alpha - \rho }{\rho \cdot \gamma}\right)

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
    rho_min: float=1e-3,
    rho_max: float=1.0,
    beta=10,
    tol: float=1e-5,
    clip: float=0.05,
) -> tuple[fem.Function, fem.Function, dict|None]:
    """
    Convert level-set function to density function space

    :param phi: level-set function, range (-1, 1)
    :param V_rho: space for the density function, typically a DG0
    :param vol_frac: target volume fraction for the design
    :param rho_min:
    :param rho_max:
    :param beta: sharpness parameter for the density mapping
    :param tol: tolerance for the bisection method to find the beta parameter
    :param clip: clip the rho value to calculate drho/dphi to prevent gradient vanish
        when the level-set value is far from the boundary

    :return:
        rho: (dg0) density function in the target function space
        drho_dphi: (dg0) sensitivity of density with respect to level-set function, used for optimization
        meta: dictionary containing the parameters used for the mapping,
            useful for debugging and analysis, return None only no valid mapping was found
    """
    assert 0 <= vol_frac <= 1, "Volume fraction must be between 0 and 1."
    msh = phi.function_space.mesh
    vols = element_volumes(msh)
    total_volume = np.sum(vols)

    # cast phi in dg0 function space
    phi_dg0 = fem.Function(V_rho)
    phi_dg0.interpolate(phi)
    phi_dg0.x.scatter_forward()
    # check the phi must be normalized
    if np.max(np.abs(phi_dg0.x.array)) > 1.0 or np.min(np.abs(phi_dg0.x.array)) < -1.0:
        warnings.warn(
            "Level-set function values exceed the expected range of (-1, 1)."
            "Considering call `normalize_levelset` first"
        )
    phi_cells = phi_dg0.x.array

    upb = rho_max
    lob = vol_frac + 1e-2
    V_phi = np.dot(_rho_from_phi(
        phi_cells,
        V_f=vol_frac,
        alpha=upb,
        beta=beta,
        rho_min=rho_min,
        rho_max=rho_max),
        vols
    )
    rho = fem.Function(V_rho)
    drho_dphi = fem.Function(rho.function_space)
    if V_phi <= vol_frac * total_volume:
        # density function is 1
        rho.x.array[:] = rho_max
        drho_dphi.x.array[:] = 0.0
        return rho, drho_dphi, None

    # bisection alpha until the volume result difference reduce to tolerance
    alpha = (upb + lob) / 2.0
    rho_cells = None
    while upb - lob > tol:
        rho_cells = _rho_from_phi(
            phi_cells,
            V_f=vol_frac,
            alpha=alpha,
            beta=beta,
            rho_min=rho_min,
            rho_max=rho_max
        )
        V_res = np.dot(rho_cells, vols) / total_volume
        if abs(V_res - vol_frac) <= tol:
            break
        elif V_res > vol_frac:
            upb = alpha   # decrease alpha
        else:
            lob = alpha   # increase alpha
        alpha = (upb + lob) / 2.0

    assert rho_cells is not None, "Density mapping failed to converge to the target volume fraction."
    rho.x.array[:] = rho_cells
    rho.x.scatter_forward()

    # also compute the derivative of density with respect to level-set for sensitivity analysis
    gamma = alpha / vol_frac - 1.0
    phi_min = _phi_from_rho(np.full(rho.x.array.shape, clip), alpha=alpha, beta=beta, V_f=vol_frac)
    phi_max = _phi_from_rho(np.full(rho.x.array.shape, alpha - clip), alpha=alpha, beta=beta, V_f=vol_frac)
    phi_clip = np.clip(phi_cells, phi_min, phi_max)  # clip to prevent gradient vanish
    drho_dphi_cells = alpha * beta * gamma * np.exp(-beta * phi_clip) / (1.0 + gamma * np.exp(-beta * phi_clip)) ** 2

    # The sensitivity is w.r.t phi, so it should be in the same space as phi
    drho_dphi.x.array[:] = drho_dphi_cells
    drho_dphi.x.scatter_forward()
    meta = {
        "alpha": alpha,
        "beta": beta,
    }
    return rho, drho_dphi, meta

def density_to_level_set(
    rho: fem.Function,
    V_phi: fem.FunctionSpace,
    vol_frac: float,
    meta: dict,
):
    """
    Convert density function to level-set function space

    :param rho: density function, typically defined on DG0 space
    :param V_phi: target function space, typically a CG1 function space
    :param vol_frac: target volume fraction for the design
    :param meta: dictionary containing the parameters used for the mapping,
        should be obtained using `level_set_to_density`, including "alpha" and "beta"
    :return:
    """
    alpha =  meta["alpha"]
    beta = meta["beta"]
    V_rho = rho.function_space
    phi_dg0 = fem.Function(V_rho)
    phi_cells = _phi_from_rho(
        rho.x.array,
        V_f=vol_frac,
        alpha=alpha,
        beta=beta,
    )
    phi_dg0.x.array[:] = phi_cells
    phi_dg0.x.scatter_forward()

    # Instead of using interpolation,
    # We can use L2 projection for better accuracy for casting to a higher order function space
    u = ufl.TrialFunction(V_phi)
    v = ufl.TestFunction(V_phi)
    a = ufl.inner(u, v) * ufl.dx
    L = ufl.inner(phi_dg0, v) * ufl.dx
    problem = LinearProblem(a, L, petsc_options_prefix="density_to_level_set_")
    phi = problem.solve()
    phi.x.scatter_forward()
    return phi

