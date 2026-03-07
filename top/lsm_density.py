import numpy as np
from dolfinx import fem, io, mesh
from cellgen.sdf import reinitialize_level_set
from cellgen.utils import heaviside_smooth, element_volumes
import ufl

"""
interface of LSM to the Density-based method 

Including convert a level-set function to a density function.
"""

def level_set_to_density(
    phi: fem.Function,
    vol_frac: float,
    rho_min: float=1e-3,
    rho_max: float=1.0,
    h: float=1e-6,
):
    """
    Convert level-set function to density function space
    :param phi: level-set function, typically defined on a CG1 function space
    :param rho_min:
    :param rho_max:
    :param h: smoothing parameter, set as min-mesh-size
    :return:
    """
    assert 0 <= vol_frac <= 1, "Volume fraction must be between 0 and 1."
    msh = phi.function_space.mesh
    alpha = (vol_frac + 1) / vol_frac

    upb = 1e5
    lob = 1e-5
    V_target = fem.assemble_scalar(fem.form(1.0 * ufl.dx(msh))) * vol_frac
    # compute binary integration first, if it less than target, map by heaviside function
    rho_heaviside = heaviside_smooth(x=phi, h=h)
    V_m = fem.assemble_scalar(fem.form(rho_heaviside * ufl.dx(msh)))
    if V_m < V_target:
        return rho_heaviside

    rho = fem.Function(phi.function_space)
    while upb - lob > 1e-5:
        mid = 0.5 * (upb + lob)
        beta = mid
        rho = 1 / (1 + alpha * ufl.exp(-beta * phi))
        V_res = fem.assemble_scalar(fem.form(rho * ufl.dx(msh)))
        # log V_res for debugging
        print(f"beta: {beta:.5e}, V_res: {V_res:.5e}, target: {V_target:.5e}")
        if V_res > V_target:
            upb = mid   # decrease beta
        else:
            lob = mid   # increase beta
    return rho

def density_to_level_set(
    rho: fem.Function,
    vol_frac: float,
    rho_min: float=1e-3,
    rho_max: float=1.0,
    h: float=1e-6,
    offset: float=0.01,
):
    """
    Convert density function to level-set function space
    :param rho: density function, typically defined on a CG1 function space
    :param vol_frac: target volume fraction for the design
    :param rho_min:
    :param rho_max:
    :param h: smoothing parameter, set as min-mesh-size
    :param offset: small offset to ensure the density function is included
    :return:
    """
    # Compute the corresponding level-set value for the target volume fraction
    target_density = (vol_frac - rho_min) / (rho_max - rho_min)
    phi = h * np.tan(np.pi * (target_density - 0.5))    # inverse of heaviside_smooth function

    uniformed_rho = (rho.x.array - rho_min) / (rho_max - rho_min)
    level_set = fem.Function(phi.function_space)
    level_set.x.array[:] = uniformed_rho - (vol_frac - offset)  # need to be reinitialized
    level_set = reinitialize_level_set(level_set)
    return level_set
