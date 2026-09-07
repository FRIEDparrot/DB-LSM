import numpy as np
from typing import Literal

OC_Method = Literal["bisection"]

def monotone_bisection_search_phi(
        beta_arr: np.ndarray,
        phi_arr: np.ndarray,
        nodal_mask: np.ndarray,
        nodal_vols: np.ndarray,
        target: float,
        lower: float,
        upper: float,
        absolute_tol: float = 0.0,
        relative_tol: float = 0.0,
        x_tol: float = 1e-15,
        max_iter: int = 60,
        dt: float = 0.01,
    ) -> tuple[float, float, np.ndarray]:
    r"""
    Solve a monotone scalar constraint by bisection.

    The callback is assumed to be monotone decreasing with respect to the
    search variable.
    """
    lb = lower
    ub = upper
    denom = max(abs(target), 1e-12)
    design_volume = float(np.sum(nodal_vols[nodal_mask]))
    if design_volume <= 0.0:
        raise ValueError("Design nodal volume must be positive for bisection search.")

    phi_trial = phi_arr.copy()
    for bisec_it in range(max_iter):
        Lmbda = 0.5 * (lb + ub)
        phi_trial = phi_arr.copy()
        phi_trial[nodal_mask] = phi_arr[nodal_mask] + dt * (beta_arr[nodal_mask] - Lmbda)
        curr_volume = np.sum(nodal_vols[nodal_mask] * (phi_trial[nodal_mask] >= 0.0)) / design_volume
        if abs(curr_volume - target) <= max(absolute_tol, relative_tol * denom):
            return Lmbda, curr_volume, phi_trial
        if ub - lb <= x_tol:
            return Lmbda, curr_volume, phi_trial
        if (curr_volume - target) / denom > 0.0:
            lb = Lmbda
        else:
            ub = Lmbda
    if bisec_it == max_iter - 1:
        print("Warning: Bisection search did not converge within the maximum number of iterations.")
    
    Lmbda = 0.5 * (lb + ub)
    phi_trial = phi_arr.copy()
    phi_trial[nodal_mask] = phi_arr[nodal_mask] + dt * (beta_arr[nodal_mask] - Lmbda)
    curr_volume = np.sum(nodal_vols[nodal_mask] * (phi_trial[nodal_mask] >= 0.0)) / design_volume
    return Lmbda, curr_volume, phi_trial

def optimization_criteria(
        rho: np.ndarray, dc_drho: np.ndarray,
        elem_vols: np.ndarray, vol_frac: float, zeta: float=0.2, precision: float = 0.001,
        lmbda_range: tuple = (1e-15, 1e6), lmbda_precision: float = 1e-15, rho_min: float = 1e-3,
        rho_max: float = 1.0, method: OC_Method = "bisection") -> float:
    r"""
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
        method (str): Method for Lagrange multiplier update. Only "bisection" is supported.


    Returns:
        Lambda (float): Lagrange multiplier value used for update.

    .. note::
        for updating part of the density and apply the design mask, it should be handled externally
    """
    rho_array = rho
    dc_array = dc_drho
    vols = elem_vols
    
    if method != "bisection":
        raise ValueError("OC only supports the bisection method.")

    design_volume_tot = float(np.sum(vols))
    lower = np.maximum(rho_min, rho_array * (1 - zeta))
    upper = np.minimum(rho_max, rho_array * (1 + zeta))

    def volume_at(lmbda: float) -> float:
        B_k = np.maximum(-dc_array / (lmbda * vols), 1e-20)
        rho_trial = np.clip(rho_array * np.sqrt(B_k), lower, upper)
        return float(np.sum(rho_trial * vols) / design_volume_tot)

    lb, ub = map(float, lmbda_range)
    if lb <= 0.0 or ub <= lb:
        raise ValueError("lambda range must contain two increasing positive values.")

    lower_volume = volume_at(lb)
    if lower_volume < vol_frac - precision:
        raise ValueError("OC target exceeds the attainable move-limited volume.")

    upper_volume = volume_at(ub)
    expansions = 0
    while upper_volume > vol_frac + precision and expansions < 64:
        lb = ub
        ub *= 10.0
        upper_volume = volume_at(ub)
        expansions += 1
    if upper_volume > vol_frac + precision:
        raise ValueError("OC could not bracket the target volume.")

    Lmbda = 0.5 * (lb + ub)
    it = 0
    while ub - lb > lmbda_precision and it < 500:
        Lmbda = 0.5 * (ub + lb)
        v_frac = volume_at(Lmbda)
        if np.abs(v_frac - vol_frac) <= precision:
            break
        it += 1
        if v_frac > vol_frac:
            lb = Lmbda
        else:
            ub = Lmbda
    if it == 500:
        print("Warning: Bisection search did not converge within the maximum number of iterations.")
    elif np.abs(v_frac - vol_frac) > 0.1:
        print("Warning: Bisection search did not converge to the desired volume fraction within the specified precision.")
    return Lmbda

def solve_optimization_criteria(
        rho: np.ndarray, dc_drho: np.ndarray,
        elem_vols: np.ndarray, vol_frac: float, zeta: float=0.2, precision: float = 0.001,
        lmbda_range: tuple = (1e-15, 1e6), lmbda_precision: float = 1e-15, rho_min: float = 1e-3,
        rho_max: float = 1.0, method: OC_Method = "bisection") -> np.ndarray:
    r"""
    Optimization Criteria Solver for density-based topology optimization. 
    
    The parameter is exact same as `optimization_criteria` function, 
        but this function returns the updated density array instead of Lagrange multiplier. 
    """
    Lmbda = optimization_criteria(
        rho, dc_drho, elem_vols, vol_frac, zeta, precision,
        lmbda_range, lmbda_precision, rho_min, rho_max, method
    )
    B_k = np.maximum(-dc_drho / (Lmbda * elem_vols), 1e-20)
    lower = np.maximum(rho_min, rho * (1 - zeta))
    upper = np.minimum(rho_max, rho * (1 + zeta))
    rho_new_arr = np.clip(
        rho * np.sqrt(B_k),
        lower,
        upper,
    )
    return rho_new_arr