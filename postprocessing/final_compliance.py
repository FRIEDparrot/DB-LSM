from dolfinx import fem
import numpy as np 

from cellgen.materials import MaterialProperty
from cellgen.mechanics import  effective_lame_params, strain_energy
from cellgen.interfaces import DensityDisplacementInterface
from cellgen.filters import DistanceBasedFilter, ProjectionFilter, ThresholdProjectionFilter

# TODO : adding function to compute final compliance on the post-processing functions

std_pf = ProjectionFilter(beta=10.0, eta=0.50)
std_tpf = ThresholdProjectionFilter(beta=20.0, eta=0.5)

"""
Example density filter : 
density_filter = DistanceBasedFilter(
    msh=msh,
    rmin=1.5 * h_min,
)
"""

def consist_density(
        rho: np.ndarray, vol_frac, 
        density_filter: DistanceBasedFilter, 
        filter_type="pf",
        design_mask: np.ndarray|None = None) -> np.ndarray:
    r"""Compute the consist density rho. for consistent compliance computation.

    Parameters
    ----------
    rho : fem.Function
        The density function.
    vol_frac : float
        The volume fraction of the structure.
    density_filter : DistanceBasedFilter
        The density filter to use for filtering the density field.
    design_mask : np.ndarray|None, optional
        The design mask to apply to the density field, by default None.
    filter_type : str, optional
        The type of filter to use, either "pf" for projection filter or "tpf" for threshold projection filter, by default "pf".
        we use beta = 10 for pf and beta = 20 for tpf.
    Returns
    -------
    float
        The compliance of the structure.
    """
    assert filter_type in ["pf", "tpf"], "Filter type must be either 'pf' or 'tpf'."
    
    rho_filtered = density_filter.apply(rho, design_mask=design_mask)
    if filter_type == "pf":
        rho_proj, _ = std_pf.apply(rho_filtered)
    elif filter_type == "tpf":
        if std_tpf.eta != vol_frac:
            std_tpf.eta = vol_frac
        rho_proj, _ = std_tpf.apply(rho_filtered)
    return rho_proj


def final_structural_strain_energy(
        rho: fem.Function, problem:DensityDisplacementInterface,
        density_filter: DistanceBasedFilter, design_mask: np.ndarray|None,
    ) -> float:
    """
    compute the final compliance of a problem
    be careful the msh of the density filter be the same with problem
    """
    rho_filtered = consist_density(
        rho=rho.x.array,
        vol_frac=0.15,
        density_filter=density_filter,
        design_mask=design_mask,
        filter_type="pf",
    )
    V0 = rho.function_space
    mat = problem.mat
    mu_arr, lmbda_arr = effective_lame_params(E=mat.E, nu=mat.nu, rho=rho_filtered, rho_min=1e-9)
    mu_fn = fem.Function(V0)
    mu_fn.x.array[:] = mu_arr
    lmbda_fn = fem.Function(V0)
    lmbda_fn.x.array[:] = lmbda_arr
    
    u_sol = problem.compute_displacement(mu_fn, lmbda_fn)
    energy_expr = strain_energy(
        mu_fn, lmbda_fn, u_sol, u_sol  # use the effective lmbda and mu here to compute the result.
    )
    energy_form = fem.form(0.5 * energy_expr)
    J = fem.assemble_scalar(
        energy_form,
    )
    return J