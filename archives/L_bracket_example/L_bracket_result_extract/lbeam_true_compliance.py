from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem

from cellgen import SIMPOptimProblemConfig
from cellgen.benchmarks import initialize_L_bracket
from cellgen.mechanics import effective_lame_params, strain, strain_energy, stress_e
from cellgen.utils import heaviside, solve_linear_problem

from demos.L_bracket import LBEAMSIMPProblem
from archives.utils import (
    function_from_array,
    heaviside_density_from_phi,
    load_saved_result,
    threshold_simp_density,
    compute_extracted_compliance,
)

RESULT_DIR = Path(__file__).resolve().parent

def compute_true_compliance(
    *,
    mat,
    msh,
    V0,
    V2,
    bcs,
    ds_load,
    rho: fem.Function,
    penalty: float = 3.5,
    rho_min: float = 1.0e-8,
    rho_max: float = 1.0,
) -> tuple[float, float]:
    r"""Compute compliance and strain energy for an extracted density field."""
    rho_arr = np.clip(rho.x.array, 0.0, 1.0)
    mu_arr, lmbda_arr = effective_lame_params(
        E=mat.E,
        nu=mat.nu,
        rho=rho_arr,
        penalty=penalty,
        rho_min=rho_min,
        rho_max=rho_max,
    )
    mu = function_from_array(V0, mu_arr, "mu_eff")
    lmbda = function_from_array(V0, lmbda_arr, "lmbda_eff")

    pressure = fem.Constant(msh, (0.0, -1.0e6))
    u = ufl.TrialFunction(V2)
    v = ufl.TestFunction(V2)
    sigma_u = stress_e(mu, lmbda, strain(u))
    a = ufl.inner(sigma_u, strain(v)) * ufl.dx
    L = ufl.inner(pressure, v) * ds_load

    u_sol = fem.Function(V2, name="displacement")
    solve_linear_problem(a, L, u_sol, bcs=bcs)
    compliance = float(fem.assemble_scalar(fem.form(strain_energy(mu, lmbda, u_sol, u_sol))))
    return compliance, 0.5 * compliance


def analyze_result(name: str, result, V0, V1, design_mask: np.ndarray) -> tuple[fem.Function, dict[str, float | str]]:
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
        rho = heaviside_density_from_phi(V0, V1, result.phi, design_mask, name)
        analysis = {
            "method": "dblsm",
            "stored_J": float(result.J),
            "stored_solid_frac": float(result.solid_frac),
            "stored_rho_mean": float(np.mean(result.rho[design_mask])),
            "heaviside_vs_stored_rho_l1": float(np.mean(np.abs(rho.x.array[design_mask] - result.rho[design_mask]))),
        }
        return rho, analysis

    if "odelsm" in lower_name:
        rho = heaviside_density_from_phi(V0, V1, result.phi, design_mask, name)
        analysis = {
            "method": "odelsm",
            "stored_solid_frac": float(result.solid_frac),
            "stored_rho_mean": float(np.mean(result.rho[design_mask])),
            "heaviside_vs_stored_rho_l1": float(np.mean(np.abs(rho.x.array[design_mask] - result.rho[design_mask]))),
        }
        return rho, analysis

    if "level_set" in lower_name or "lsm" in lower_name:
        rho = heaviside_density_from_phi(V0, V1, result.phi, design_mask, name)
        analysis = {
            "method": "lsm",
            "stored_J": float(result.J),
            "stored_solid_frac": float(result.solid_frac),
        }
        return rho, analysis

    raise ValueError(f"Unsupported result type for {name}")


def main() -> None:
    mat, msh, V1, V2, _, bcs, ds_load, design_mask = initialize_L_bracket()
    V0 = fem.functionspace(msh, ("DG", 0))

    result_paths = sorted(RESULT_DIR.glob("*.npy"))
    rows: list[dict[str, float | str]] = []

    for path in result_paths:
        result = load_saved_result(path)
        rho, analysis = analyze_result(path.name, result, V0, V1, design_mask)
        # compliance, strain_energy_val = compute_true_compliance(
        #     mat=mat,
        #     msh=msh,
        #     V0=V0,
        #     V2=V2,
        #     bcs=bcs,
        #     ds_load=ds_load,
        #     rho=rho,
        # )
        prob = LBEAMSIMPProblem(SIMPOptimProblemConfig(vol_frac=0.4))
        compliance = compute_extracted_compliance(
            problem=prob,
            rho_arr=rho.x.array,
            rho_min=1.0e-8,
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


if __name__ == "__main__":
    main()
