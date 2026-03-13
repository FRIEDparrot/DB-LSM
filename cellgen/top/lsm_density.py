import numpy as np
from dolfinx import fem, io, mesh
from cellgen.utils import heaviside_smooth_array, element_volumes
from cellgen.sdf import reinitialize_level_set
import ufl

"""
interface of LSM to the Density-based method 

Including convert a level-set function to a density function.
"""

def _density_from_phi(
    values: np.ndarray,
    alpha: float,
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
    exp_arg = np.clip(-beta * values, -50.0, 50.0)
    rho = alpha * (1.0 - np.exp(exp_arg)) / (1.0 +  np.exp(exp_arg))
    return np.clip(rho, rho_min, rho_max)

def normalize_levelset(
    phi,
    h_min:float,
    factor:float=5.0,
):
    """
    Normalize the level-set function to be in the range of (-1, 1)
        for better density mapping.

    :param phi:
    :param h_min:
    :param factor:
    :return:
    """
    # reinitialize the level-set function to be a signed distance function
    phi_reinit = reinitialize_level_set(phi)
    phi_array = phi_reinit.x.array / (h_min * factor)
    phi_reinit.x.array[:] = np.clip(phi_array, -1.0, 1.0)
    phi_reinit.x.scatter_forward()
    return phi_reinit

def level_set_to_density(
    phi: fem.Function,
    V_rho: fem.FunctionSpace,
    vol_frac: float,
    h_min: float,
    rho_min: float=1e-3,
    rho_max: float=1.0,
    beta=10,
    tol: float=1e-5,
    factor: float=5.0,
):
    """
    Convert level-set function to density function space

    :param phi: level-set function, range (-1, 1)
    :param V_rho: space for the density function, typically a DG0
    :param h_min: minimum mesh size, used for normalizing the level-set function
    :param vol_frac: target volume fraction for the design
    :param rho_min:
    :param rho_max:
    :param beta: sharpness parameter for the density mapping
    :param tol: tolerance for the bisection method to find the beta parameter
    :param factor: scaling factor for normalizing the level-set function, typically 5.0
    :return:
    """
    assert 0 <= vol_frac <= 1, "Volume fraction must be between 0 and 1."
    msh = phi.function_space.mesh
    vols = element_volumes(msh)
    total_volume = np.sum(vols)

    # cast phi in dg0 function space
    phi_nom = normalize_levelset(phi, h_min=h_min, factor=factor)
    phi_dg0 = fem.Function(V_rho)
    phi_dg0.interpolate(phi_nom)
    phi_dg0.x.scatter_forward()
    phi_cells = phi_dg0.x.array

    upb = rho_max
    lob = 1e-5
    V_phi = np.dot(_density_from_phi(
        phi_cells,
        alpha=upb,
        beta=beta,
        rho_min=rho_min,
        rho_max=rho_max),
        vols
    )
    rho = fem.Function(V_rho)
    if V_phi <= vol_frac * total_volume:
        # density function is 1
        rho.x.array[:] = rho_max
        return rho

    # bisection alpha until the volume result difference reduce to tolerance
    alpha = (upb + lob) / 2.0
    while True:
        rho_cells = _density_from_phi(
            phi_cells,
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
