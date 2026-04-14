import numpy as np 
from dolfinx import fem
from typing import Literal

OC_Method = Literal["asymptotic", "bisection"]

def optimization_criteria(
        rho: np.ndarray, dc_drho: np.ndarray,
        elem_vols: np.ndarray, vol_frac: float, zeta: float=0.2, precision: float = 0.001,
        lmbda_range: tuple = (1e-15, 1e6), lmbda_precision: float = 1e-15, rho_min: float = 1e-3,
        rho_max: float = 1.0, method: OC_Method = "asymptotic") -> tuple[np.ndarray, float]:
    """
    Optimization Criteria Solver for density-based topology optimization.
    
    Args:
        rho : Current density function.
        dc_drho : Sensitivity of the objective function w.r.t. density.
        elem_vols (np.ndarray): Element volumes.
        vol_frac (float): Target volume fraction.
        zeta (float): Move limit for density update.
        precision (float): Tolerance for volume constraint satisfaction.
        lmbda_range (tuple): Initial range for Lagrange multiplier bisection.
        lmbda_precision (float): Tolerance for Lagrange multiplier bisection.
        rho_min (float): Minimum density.
        rho_max (float): Maximum density.
        method (str): Method for Lagrange multiplier update ("bisection" or "asymptotic").

    For the proof of asymptotic algorithm, see `docs/proofs/OC_Asymptotic_Proof.pdf`.

    Returns:
        Lambda (float): Lagrange multiplier value used for update.

    .. note::
        for updating part of the density and apply the design mask, it should be handled externally
    """
    rho_array = rho
    dc_array = dc_drho
    vols = elem_vols
    
    design_volume_tot = float(np.sum(vols))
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
        Lmbda = -float(np.sum(dc_array * vols))/ (vol_frac * design_volume_tot) ** 2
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
    return Lmbda
