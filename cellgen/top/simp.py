from dolfinx import fem
import numpy as np

from cellgen.utils import element_volumes

def effective_lame_params(
    E: float, nu: float, rho: fem.Function, penalty: float=3.5,
    rho_min: float=1e-3, rho_max: float=1.0):
    """
    Compute Lamé parameters.
    
    Used for SIMP interpolation of material properties.
    """    
    rho_arr = rho.x.array
    E_eff = E * (rho_min + (rho_max - rho_min) * rho_arr ** penalty)
    mu = E_eff / (2 * (1 + nu))
    lmbda = E_eff * nu / ((1 + nu) * (1 - 2 * nu))
    
    lmbda_func = fem.Function(rho.function_space)
    mu_func = fem.Function(rho.function_space) 
    lmbda_func.x.array[:] = lmbda
    mu_func.x.array[:] = mu
    return lmbda_func, mu_func


def optimization_criteria(
    rho: fem.Function,
    dc_drho: fem.Function,
    vol_frac: float, 
    zeta: float=0.2,
    precision: float=0.001,
    lmbda_range: tuple=(1e-10, 1e5),
    lmbda_precision: float=1e-8,
    rho_min: float=1e-3,
    rho_max: float=1.0,
):
    """
    Vectorized OC update with global volume constraint enforced by bisection on Λ.
    
    Args:
        rho (fem.Function): Current density function.
        dc_drho (fem.Function): Sensitivity of the objective function w.r.t.
            the density.
        vol_frac (float): Target volume fraction.
        zeta (float, optional): Move limit for density update. Defaults to 0. 
        precision (float, optional): Tolerance for volume constraint satisfaction.
            Defaults to 0.001.
        lmbda_range (tuple, optional): Initial range for Lagrange multiplier 
            bisection. Defaults to (1e-10, 1e5).
        lmbda_precision (float, optional): Tolerance for Lagrange multiplier
            bisection. Defaults to 1e-8.
    
    Returns:
        fem.Function: Updated density function after OC update.
    """
    V = rho.function_space
    rho_array = rho.x.array
    V_array = element_volumes(V.mesh)
    volume_tot = np.sum(V_array)
    dc_array = dc_drho.x.array
    lb, ub = lmbda_range 
    
    Lmbda = 0.5 * (lb + ub)   # Initialize Lagrange multiplier
    iter = 0 
    while ub - lb > lmbda_precision and iter < 40:  # Fixed iterations instead of while loop
        # Ensure B_k is positive before sqrt (clamp negative values) 
        Lmbda = 0.5 * (ub + lb)
            
        # Vectorized OC update: B_k = -dc/drho / Lambda
        B_k = np.maximum(-dc_array / Lmbda, 1e-10)
        rho_new_arr = rho_array * np.sqrt(B_k)
        rho_new_arr = np.clip(np.clip(rho_new_arr, rho_array * (1 - zeta), rho_array * (1 + zeta)), rho_min, rho_max)
        
        # **Use new rho to compute vfrac**
        vfrac = np.sum(rho_new_arr * V_array) / volume_tot # total mass
        if vfrac > vol_frac:
            lb = Lmbda
        else:
            ub = Lmbda
            
        # Stop if target volume is reached within tolerance 
        if np.abs(vfrac - vol_frac) <= precision:
            break
        iter += 1
    Lmbda = 0.5 * (ub + lb)
    B_k =  np.maximum(-dc_array / Lmbda, 1e-10)
    rho_sol_array = rho_array * np.sqrt(B_k)
    rho_sol_array = np.clip(np.clip(rho_sol_array, rho_array * (1 - zeta), rho_array * (1 + zeta)), rho_min, rho_max)
    
    # check the volume constraint
    current_volume = np.sum(rho_sol_array * V_array) / volume_tot
    if np.abs(np.sum(current_volume -  vol_frac))  > 0.05:
        print(
            "Warning: Volume constraint not satisfied! Try to change lmbda_range."
            "current volume:", current_volume, "target volume:", vol_frac
        )
        
    rho_sol = fem.Function(rho.function_space)
    rho_sol.x.array[:] = rho_sol_array
    return rho_sol