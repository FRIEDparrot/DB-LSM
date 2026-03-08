import numpy as np
from dolfinx import fem, io, mesh
from cellgen.sdf import reinitialize_level_set
from cellgen.utils import heaviside_smooth_array, element_volumes
import ufl

"""
interface of LSM to the Density-based method 

Including convert a level-set function to a density function.
"""


def _density_from_phi(
    values: np.ndarray,
    alpha: float,
    beta: float,
    rho_min: float=1e-3,
    rho_max: float=1.0,
) -> np.ndarray:
    exp_arg = np.clip(-beta * values, -50.0, 50.0)
    base = 1.0 / (1.0 + alpha * np.exp(exp_arg))   # since rho
    return rho_min + (rho_max - rho_min) * base


def level_set_to_density(
    phi: fem.Function,
    V_rho: fem.FunctionSpace,
    vol_frac: float,
    rho_min: float=1e-3,
    rho_max: float=1.0,
    h: float=1e-6,
    tol: float=1e-5
):
    """
    Convert level-set function to density function space
    :param phi: level-set function
    :param V_rho: space for the density function, typically a DG0
    :param vol_frac: target volume fraction for the design
    :param rho_min:
    :param rho_max:
    :param h: smoothing parameter for heaviside, set as min-mesh-size
    :param tol: tolerance for the bisection method to find the beta parameter
    :return:
    """
    assert 0 <= vol_frac <= 1, "Volume fraction must be between 0 and 1."
    msh = phi.function_space.mesh
    volumes = element_volumes(msh)
    total_volume = np.sum(volumes)

    phi_dg0 = fem.Function(V_rho)
    phi_dg0.interpolate(phi)
    phi_dg0.x.scatter_forward()
    phi_cells = phi_dg0.x.array

    # corrected volume fraction
    vol_frac_corr =  rho_min + (rho_max - rho_min) * vol_frac
    alpha = (vol_frac_corr + 1) / vol_frac_corr

    # direct convert case
    rho_heaviside_cells = rho_min + (rho_max - rho_min) * heaviside_smooth_array(phi_cells, h)
    V_m = np.dot(rho_heaviside_cells, volumes) / total_volume

    if V_m < vol_frac:
        rho_func = fem.Function(phi.function_space)
        rho_func.x.array[:] = rho_min + (rho_max - rho_min) * heaviside_smooth_array(phi.x.array, h)
        rho_func.x.scatter_forward()
        return rho_func

    # bisection until the volume result difference reduce to tolerance
    upb = 1e5
    lob = 1e-5
    beta = (upb + lob) / 2.0
    while True:
        rho_cells = _density_from_phi(phi_cells, alpha, beta, rho_min, rho_max)
        V_res = np.dot(rho_cells, volumes) / total_volume
        if abs(V_res - vol_frac) <= tol:
            break
        elif V_res > vol_frac:
            upb = beta   # decrease beta
        else:
            lob = beta   # increase beta
        beta = (upb + lob) / 2.0

    rho = fem.Function(phi.function_space)
    rho.x.array[:] = _density_from_phi(phi.x.array, alpha, beta, rho_min, rho_max)
    rho.x.scatter_forward()
    return rho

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
    :param rho_min:
    :param rho_max:
    :param h: smoothing parameter, set as min-mesh-size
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

    level_set = reinitialize_level_set(level_set_raw)
    return level_set