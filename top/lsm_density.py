import warnings

import numpy as np
from dolfinx import fem
from cellgen.optim import optimization_criteria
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
    """
    Map the level-set to a density value.
    Level set should in  range (-1, 1)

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
    rho = alpha * (1.0 - np.exp(exp_arg)) / (1.0 + gamma * np.exp(exp_arg))
    return np.clip(rho, rho_min, rho_max)

def _phi_from_rho(
    rho: np.ndarray,
    alpha: float,
    V_f: float,
    beta: float=10,
) -> np.ndarray:
    """
    Map the density value to level-set value.
    Level set should in  range (-1, 1)

    :param rho:
    :param alpha: scale parameter, maximum 1 to map level-set field to density
    :param beta: sharpness parameter, use 25 as default value (can increase beta during optimization)
    :return: phi
    """
    assert alpha > V_f, "Alpha must be greater than the target volume fraction."
    gamma = alpha / V_f - 1.0
    exp_arg = 1 / (alpha * gamma) * (alpha - rho)  * 1.0
    phi = - 1.0 / beta * np.log(exp_arg - 1.0)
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
) -> tuple[fem.Function, fem.Function]:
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
    drho_dphi = fem.Function(V_rho)
    if V_phi <= vol_frac * total_volume:
        # density function is 1
        rho.x.array[:] = rho_max
        drho_dphi.x.array[:] = 0.0
        return rho, drho_dphi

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
    phi_min = _phi_from_rho(clip)
    phi_max = _phi_from_rho(alpha - clip)
    phi_clip = np.clip(phi_cells, phi_min, phi_max)  # clip to prevent gradient vanish
    drho_dphi_cells = alpha * beta * gamma * np.exp(-beta * phi_clip) / (1.0 + gamma * np.exp(-beta * phi_clip)) ** 2
    drho_dphi.x.array[:] = drho_dphi_cells
    drho_dphi.x.scatter_forward()
    return rho, drho_dphi

def density_to_level_set(
    rho: fem.Function,
    V_phi: fem.FunctionSpace,
    vol_frac: float,
    offset: float=1e-3,
):
    """
    Convert density function to level-set function space
    :param rho: density function, typically defined on DG0 space
    :param V_phi: target function space, typically a CG1 function space
    :param vol_frac: target volume fraction for the design
    :param offset: add a small offset to ensure the vol_frac is > 0 in level-set
    :return:
    """
    # Compute the corresponding level-set value for the target volume fraction
    rho_phi = fem.Function(V_phi)
    rho_phi.interpolate(rho)
    rho_phi.x.scatter_forward()
    level_set_raw = fem.Function(V_phi)             # compute on the same function space as rho
    level_set_raw.x.array[:] = (rho.x.array + offset) - vol_frac  #  small  need to be reinitialized
    level_set_raw.x.scatter_forward()
    return level_set_raw
