import numpy as np 
from dolfinx import fem
from typing import Literal

OC_Method = Literal["asymptotic", "bisection"]

def optimization_criteria(rho: fem.Function, dc_drho: fem.Function, elem_vols: np.ndarray, vol_frac: float,
                          design_mask: np.ndarray = None, zeta: float = 0.2, precision: float = 0.001,
                          lmbda_range: tuple = (1e-15, 1e6), lmbda_precision: float = 1e-15, rho_min: float = 1e-3,
                          rho_max: float = 1.0, method: OC_Method = "asymptotic") -> tuple[fem.Function, float]:
    """
    Vectorized OC update with design domain support.
    
    Args:
        rho (fem.Function): Current density function.
        elem_vols (np.ndarray): Element volumes.
        dc_drho (fem.Function): Sensitivity of the objective function w.r.t. density.
        vol_frac (float): Target volume fraction.
        design_mask (np.ndarray): Boolean mask for design region (True = designable).
                                  If None, all elements are designable.
        zeta (float): Move limit for density update.
        precision (float): Tolerance for volume constraint satisfaction.
        lmbda_range (tuple): Initial range for Lagrange multiplier bisection.
        lmbda_precision (float): Tolerance for Lagrange multiplier bisection.
        rho_min (float): Minimum density.
        rho_max (float): Maximum density.
        method (str): Method for Lagrange multiplier update ("bisection" or "asymptotic").
    
    Returns:
        fem.Function: Updated density function after OC update.
        float: Final Lagrange multiplier value used for update.
    """
    # If no mask provided, optimize everything
    if design_mask is None:
        design_mask = np.ones(len(rho.x.array), dtype=bool)
    rho_array = rho.x.array[design_mask]

    dc_array = dc_drho.x.array[design_mask]
    vols = elem_vols[design_mask]
    
    design_volume_tot = np.sum(vols) 

    if method == "bisection":
        lb, ub = lmbda_range
        Lmbda = 0.5 * (lb + ub)
        it = 0
        while ub - lb > lmbda_precision and it < 60:
            Lmbda = 0.5 * (ub + lb)
            B_k = np.maximum(-dc_array / Lmbda, 1e-20)
            lower = np.maximum(rho_min, rho_array * (1 - zeta))
            upper = np.minimum(rho_max, rho_array * (1 + zeta))
            
            # Apply OC update only to design region
            rho_new_arr = np.clip(
                rho_array * np.sqrt(B_k),
                lower,
                upper,
            )
            v_frac = np.sum(rho_new_arr * vols) / design_volume_tot
            if np.abs(v_frac - vol_frac) <= precision:
                break
            it += 1
            if v_frac > vol_frac:
                lb = Lmbda
            else:
                ub = Lmbda

    elif method == "asymptotic":
        Lmbda = -np.sum(dc_array * vols) / (vol_frac * design_volume_tot) ** 2
        it = 0
        while it < 60:
            B_k = np.maximum(-dc_array / Lmbda, 1e-10)
            
            rho_ast = rho_array * np.sqrt(B_k) 
            rho_new = np.clip(
                rho_ast,
                np.maximum(rho_min, rho_array * (1 - zeta)),
                np.minimum(rho_max, rho_array * (1 + zeta)),
            )
            v_frac = np.sum(rho_new * vols) / design_volume_tot
            if np.abs(v_frac - vol_frac) <= precision:
                break
            else :
                Lmbda = Lmbda * (v_frac / vol_frac) ** 2
            it = it + 1
    else:
        raise ValueError("Invalid method for Lagrange multiplier update. Choose 'bisection' or 'asymptotic'.")     
    # Optimized: avoid redundant array creation and computation
    B_k = np.maximum(-dc_array / Lmbda, 1e-10)
    lower = np.maximum(rho_min, rho_array * (1 - zeta))
    upper = np.minimum(rho_max, rho_array * (1 + zeta))
    
    # Create result array and fill non-design region with max density
    rho_sol_array = np.full_like(rho.x.array, rho_max)
    # Update design region using already computed B_k, lower, upper
    rho_sol_array[design_mask] = np.clip(rho_array * np.sqrt(B_k), lower, upper)
    
    # Check volume constraint in design region only
    rho_sol_design = rho_sol_array[design_mask]
    current_volume = np.sum(rho_sol_design * vols) / design_volume_tot 
    if np.abs(current_volume - vol_frac) > 0.05:
        print(
            f"Warning: Volume constraint not satisfied! "
            f"Current: {current_volume:.4f}, Target: {vol_frac:.4f}"
        )
    
    rho_sol = fem.Function(rho.function_space)
    rho_sol.x.array[:] = rho_sol_array
    return rho_sol, Lmbda
