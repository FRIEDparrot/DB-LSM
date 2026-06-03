from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem

from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.mechanics import effective_lame_params, strain, strain_energy, stress_e
from cellgen.utils import heaviside, solve_linear_problem


REPO_ROOT = Path(__file__).resolve().parents[3]

simp_result = REPO_ROOT / "archives/Cantilever_example/simp_oc/simp_results/simp_density.npy"
dblsm_elem_result = REPO_ROOT / "archives/Cantilever_example/dblsm_oc_density_only/results/dblsm_best_result.npy"
dblsm_grad_result = REPO_ROOT / "archives/Cantilever_example/dblsm_mma_drv_trans_density/mma_bridged/dblsm_best_result.npy"
lsm_result = REPO_ROOT / "archives/Cantilever_example/levelset_method/level_set_optim_results/level_set_final_result.npy"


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


def heaviside_density_from_phi(V0, V1, phi_values: np.ndarray, name: str) -> fem.Function:
    r"""Convert a saved level-set array into a DG0 density via Heaviside extraction."""
    phi = function_from_array(V1, phi_values, f"{name}_phi")
    rho = fem.Function(V0, name=f"{name}_rho")
    rho.interpolate(fem.Expression(heaviside(phi), V0.element.interpolation_points))
    rho.x.scatter_forward()
    return rho


def threshold_simp_density(V0, density_values: np.ndarray, threshold: float = 0.5) -> fem.Function:
    r"""Extract a binary DG0 density from the saved SIMP density field."""
    rho_raw = function_from_array(V0, density_values, "simp_raw_density")
    rho = fem.Function(V0, name="simp_extracted_density")
    rho.x.array[:] = np.where(rho_raw.x.array >= threshold, 1.0, 0.0)
    rho.x.scatter_forward()
    return rho


def compute_extracted_strain_energy(
    *,
    mat,
    msh,
    V0,
    V2,
    bcs,
    ds_load,
    rho: fem.Function,
    penalty: float = 3.5,
    rho_min: float = 1.0e-3,
    rho_max: float = 1.0,
) -> float:
    r"""Solve the elasticity system for an extracted density and return the strain energy."""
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

    traction = fem.Constant(msh, (0.0, -1.5e6))
    u = ufl.TrialFunction(V2)
    v = ufl.TestFunction(V2)
    sigma_u = stress_e(mu, lmbda, strain(u))
    a = ufl.inner(sigma_u, strain(v)) * ufl.dx
    L = ufl.inner(traction, v) * ds_load

    u_sol = fem.Function(V2, name="displacement")
    solve_linear_problem(a, L, u_sol, bcs=bcs)
    J_form = fem.form(strain_energy(mu, lmbda, u_sol, u_sol))
    return float(fem.assemble_scalar(J_form))


def main() -> None:
    mat, msh, V1, V2, _, bcs, ds_load = initialize_cantilever_example_mid(
        L=1.0,
        H=0.5,
        elx=100,
        ely=50,
        hole_x=6,
        hole_y=4,
    )
    V0 = fem.functionspace(msh, ("DG", 0))

    simp_density = load_saved_result(simp_result)
    dblsm_elem = load_saved_result(dblsm_elem_result)
    dblsm_grad = load_saved_result(dblsm_grad_result)
    lsm_final = load_saved_result(lsm_result)

    extracted_fields = {
        "simp": threshold_simp_density(V0, simp_density),
        "dblsm_oc": heaviside_density_from_phi(V0, V1, dblsm_elem.phi, "dblsm_oc"),
        "dblsm_mma": heaviside_density_from_phi(V0, V1, dblsm_grad.phi, "dblsm_mma"),
        "lsm": heaviside_density_from_phi(V0, V1, lsm_final.phi, "lsm"),
    }

    energies = {
        name: compute_extracted_strain_energy(
            mat=mat,
            msh=msh,
            V0=V0,
            V2=V2,
            bcs=bcs,
            ds_load=ds_load,
            rho=rho,
        )
        for name, rho in extracted_fields.items()
    }

    if msh.comm.rank == 0:
        for name, energy in energies.items():
            print(f"{name}: extracted strain energy = {energy:.6e}")


if __name__ == "__main__":
    main()
