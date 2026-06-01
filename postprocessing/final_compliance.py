from dolfinx import fem
import numpy as np 

from cellgen.filters import DistanceBasedFilter, ProjectionFilter, ThresholdProjectionFilter

# TODO : adding function to compute final compliance on the post-processing functions

std_pf = ProjectionFilter(beta=10.0, eta=0.50)
std_tpf = ThresholdProjectionFilter(beta=20.0, eta=0.5)


def consist_density(
        rho: np.ndarray, vol_frac, 
        density_filter: DistanceBasedFilter, 
        filter_type="pf",
        design_mask: np.ndarray|None = None) -> np.ndarray:
    """Compute the consist density rho. for consistent compliance computation.

    Parameters
    ----------
    rho : fem.Function
        The density function.
    u : fem.Function
        The displacement function.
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