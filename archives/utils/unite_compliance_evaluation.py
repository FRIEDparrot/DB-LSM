from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem

from cellgen.benchmarks import initialize_L_bracket
from cellgen.mechanics import effective_lame_params, strain, strain_energy, stress_e
from cellgen.utils import heaviside, solve_linear_problem
from cellgen.interfaces import DensityDisplacementInterface

def load_saved_result(path: Path):
    r"""Load either a plain NumPy array or a scalar object result."""
    result = np.load(path, allow_pickle=True)
    if isinstance(result, np.ndarray) and result.dtype != object:
        return result
    if isinstance(result, np.ndarray) and result.shape == ():
        return result.item()
    return result


def function_from_array(V, values: np.ndarray, name: str) -> fem.Function:
    r"""Create a function on ``V`` from a flat array."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    fn = fem.Function(V, name=name)
    if fn.x.array.size != values.size:
        raise ValueError(
            f"Size mismatch for {name}: expected {fn.x.array.size}, got {values.size}."
        )
    fn.x.array[:] = values
    fn.x.scatter_forward()
    return fn


def threshold_simp_density(
    V0,
    density_values: np.ndarray,
    design_mask: np.ndarray | None = None,
    threshold: float = 0.5,
) -> fem.Function:
    r"""Extract a binary density field from a saved SIMP density array."""
    rho_raw = function_from_array(V0, density_values, "simp_raw_density")
    rho = fem.Function(V0, name="simp_extracted_density")
    rho.x.array[:] = np.where(rho_raw.x.array >= threshold, 1.0, 1e-10)
    design_mask = np.ones_like(rho.x.array, dtype=bool) if design_mask is None else design_mask
    rho.x.array[~design_mask] = 1e-10
    rho.x.scatter_forward()
    return rho


def heaviside_density_from_phi(
    V0,
    V1,
    phi_values: np.ndarray,
    design_mask: np.ndarray | None = None,
    name: str = "heaviside_density",
) -> fem.Function:
    r"""Extract a binary DG0 density from a saved level-set field."""
    phi = function_from_array(V1, phi_values, f"{name}_phi")
    rho = fem.Function(V0, name=f"{name}_rho")
    rho.interpolate(fem.Expression(heaviside(phi), V0.element.interpolation_points))
    design_mask = np.ones_like(rho.x.array, dtype=bool) if design_mask is None else design_mask
    rho.x.array[~design_mask] = 0.0
    rho.x.scatter_forward()
    return rho


def compute_extracted_compliance(
    problem: DensityDisplacementInterface,
    rho_arr: np.ndarray,
    penalty: float = 3.5,
    rho_min: float = 1.0e-3,
    rho_max: float = 1.0,
) -> float:
    rho_arr = np.clip(rho_arr, 0.0, 1.0)
    mu_arr, lmbda_arr = effective_lame_params(
        E=problem.mat.E,
        nu=problem.mat.nu,
        rho=rho_arr,
        penalty=penalty,
        rho_min=rho_min,
        rho_max=rho_max,
    )
    V0_p = fem.functionspace(problem.msh, ("DG", 0))
    mu_fn, lmbda_fn = function_from_array(V0_p, mu_arr, "mu_eff"), function_from_array(V0_p, lmbda_arr, "lmbda_eff")
    u_sol = problem.compute_displacement(mu_fn, lmbda_fn)
    compliance = float(fem.assemble_scalar(fem.form(strain_energy(mu_fn, lmbda_fn, u_sol, u_sol))))
    return compliance