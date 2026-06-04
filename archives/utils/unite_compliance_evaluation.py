from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem

from cellgen.problems import SIMPOptimProblem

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

def analyze_stored_pkl_result(name: str, result, V0, V1, design_mask: np.ndarray) -> tuple[fem.Function, dict[str, float | str]]:
    r"""Convert the saved payload into an extracted density and collect summary metrics."""
    if isinstance(result, np.ndarray):
        rho = threshold_simp_density(V0, result, design_mask)
        analysis = {
            "method": "simp",
            "raw_mean_density": float(np.mean(result[design_mask])),
        }
        return rho, analysis

    lower_name = name.lower()
    if "dblsm" in lower_name:
        rho = heaviside_density_from_phi(V0, V1, result.phi, name=name)
        analysis = {
            "method": "dblsm",
            "stored_J": float(result.J),
            "stored_solid_frac": float(result.solid_frac),
            "stored_rho_mean": float(np.mean(result.rho[design_mask])),
            "heaviside_vs_stored_rho_l1": float(np.mean(np.abs(rho.x.array[design_mask] - result.rho[design_mask]))),
        }
        return rho, analysis

    if "odelsm" in lower_name:
        rho = heaviside_density_from_phi(V0, V1, result.phi, name=name)
        analysis = {
            "method": "odelsm",
            "stored_solid_frac": float(result.solid_frac),
            "stored_rho_mean": float(np.mean(result.rho[design_mask])),
            "heaviside_vs_stored_rho_l1": float(np.mean(np.abs(rho.x.array[design_mask] - result.rho[design_mask]))),
        }
        return rho, analysis

    if "level_set" in lower_name or "lsm" in lower_name:
        rho = heaviside_density_from_phi(V0, V1, result.phi, name=name)
        analysis = {
            "method": "lsm",
            "stored_J": float(result.J),
            "stored_solid_frac": float(result.solid_frac),
        }
        return rho, analysis

    raise ValueError(f"Unsupported result type for {name}")


def report_all_compliance_results(result_dir: Path, problem:SIMPOptimProblem, rho_min=1.0e-3):
    """
    Analyze all saved results in the given directory, extract compliance values, and print a summary report.
    """
    result_paths = sorted(result_dir.glob("*.npy"))
    rows: list[dict[str, float | str]] = []
    msh = problem.msh
    V0 = problem.V0
    V1 = fem.functionspace(msh, ("P", 1))
    design_mask = problem.design_mask
    for path in result_paths:
        result = load_saved_result(path)
        rho, analysis = analyze_stored_pkl_result(path.name, result, V0, V1, design_mask)
        
        compliance = compute_extracted_compliance(
            problem=problem,
            rho_arr=rho.x.array,
            rho_min=rho_min,
        )
        strain_energy_val = 0.5 * compliance

        row = {
            "file": path.name,
            "method": analysis["method"],
            "true_compliance": compliance,
            "true_strain_energy": strain_energy_val,
            "extracted_solid_frac": float(np.mean(rho.x.array[design_mask] > 0.5)),
            "extracted_mean_density": float(np.mean(rho.x.array[design_mask])),
        }
        row.update(analysis)
        rows.append(row)

    if msh.comm.rank == 0:
        for row in rows:
            print(f"file: {row['file']}")
            print(f"  method: {row['method']}")
            print(f"  true_compliance: {row['true_compliance']:.6e}")
            print(f"  true_strain_energy: {row['true_strain_energy']:.6e}")
            print(f"  extracted_solid_frac: {row['extracted_solid_frac']:.6f}")
            print(f"  extracted_mean_density: {row['extracted_mean_density']:.6f}")
            if "raw_mean_density" in row:
                print(f"  raw_mean_density: {row['raw_mean_density']:.6f}")
            if "stored_J" in row:
                print(f"  stored_J: {row['stored_J']:.6e}")
            if "stored_solid_frac" in row:
                print(f"  stored_solid_frac: {row['stored_solid_frac']:.6f}")
            if "stored_rho_mean" in row:
                print(f"  stored_rho_mean: {row['stored_rho_mean']:.6f}")
            if "heaviside_vs_stored_rho_l1" in row:
                print(f"  heaviside_vs_stored_rho_l1: {row['heaviside_vs_stored_rho_l1']:.6e}")
            print("") 
    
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
    r"""Extract a binary density field from a saved full-domain SIMP density array."""
    rho_raw = function_from_array(V0, density_values, "simp_raw_density")
    rho = fem.Function(V0, name="simp_extracted_density")
    rho.x.array[:] = np.where(rho_raw.x.array >= threshold, 1.0, 1e-10)
    rho.x.scatter_forward()
    return rho


def heaviside_density_from_phi(
    V0,
    V1,
    phi_values: np.ndarray,
    design_mask: np.ndarray | None = None,
    name: str = "heaviside_density",
) -> fem.Function:
    r"""Extract a binary DG0 density from a saved full-domain level-set field."""
    phi = function_from_array(V1, phi_values, f"{name}_phi")
    rho = fem.Function(V0, name=f"{name}_rho")
    rho.interpolate(fem.Expression(heaviside(phi), V0.element.interpolation_points))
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
