import csv
from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem

from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.filters import ThresholdProjectionFilter, ProjectionFilter
from cellgen.mechanics import effective_lame_params, strain, stress_e
from cellgen.utils import solve_linear_problem


def compute_displacement(msh, V2, bcs, ds_load, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
    traction = fem.Constant(msh, (0.0, -1.5e6))
    u = ufl.TrialFunction(V2)
    v = ufl.TestFunction(V2)
    epsilon_u = strain(u)
    epsilon_v = strain(v)
    sigma_u = stress_e(mu, lmbda, epsilon_u)
    a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
    L = ufl.inner(traction, v) * ds_load
    u_sol = fem.Function(V2)
    solve_linear_problem(a, L, u_sol, bcs=bcs)
    return u_sol


def compute_compliance(
    *,
    mat,
    msh,
    V0,
    V2,
    bcs,
    ds_load,
    rho: np.ndarray,
    penalty: float,
    rho_min: float,
    rho_max: float,
) -> float:
    if rho.shape[0] != V0.dofmap.index_map.size_local:
        raise ValueError("Density array size does not match DG0 element count.")
    mu, lmbda = effective_lame_params(
        E=mat.E,
        nu=mat.nu,
        rho=rho,
        penalty=penalty,
        rho_min=rho_min,
        rho_max=rho_max,
    )
    mu_func = fem.Function(V0)
    mu_func.x.array[:] = mu
    lmbda_func = fem.Function(V0)
    lmbda_func.x.array[:] = lmbda
    u = compute_displacement(msh, V2, bcs, ds_load, mu_func, lmbda_func)

    epsilon = strain(u)
    sigma_u0 = stress_e(mat.mu, mat.lmbda, epsilon)
    v = ufl.TestFunction(V0)
    J_expr = ufl.inner(sigma_u0, epsilon) * v * ufl.dx
    J_i = fem.assemble_vector(fem.form(J_expr))
    J_cell = J_i.array

    rho_p = rho_min + (1.0 - rho_min) * rho ** penalty
    return float(np.sum(rho_p * J_cell))


def read_history_bounds(path: Path) -> tuple[float | None, float | None]:
    if not path.exists():
        return None, None
    first_row = None
    last_row = None
    with path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if first_row is None:
                first_row = row
            last_row = row
    first_val = float(first_row["strain_energy"]) if first_row and first_row["strain_energy"] else None
    last_val = float(last_row["strain_energy"]) if last_row and last_row["strain_energy"] else None
    return first_val, last_val


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    simp_density_path = repo_root / "archives/Cantilever_example/simp_oc/simp_results/simp_density.npy"
    lsm_density_path = repo_root / "archives/Cantilever_example/dblsm_oc_density_only/results/density_lsm_density.npy"
    simp_history_path = repo_root / "archives/Cantilever_example/simp_oc/simp_results/simp_history.csv"
    lsm_history_path = repo_root / "archives/Cantilever_example/dblsm_oc_density_only/results/history.csv"

    mat, msh, _, V2, _, bcs, ds_load = initialize_cantilever_example_mid(
        L=1.0,
        H=0.5,
        elx=100,
        ely=50,
        hole_x=6,
        hole_y=4,
    )
    V0 = fem.functionspace(msh, ("DG", 0))

    rho_simp = np.load(simp_density_path)
    rho_lsm = np.load(lsm_density_path)

    threshold_proj_filter = ThresholdProjectionFilter(beta=20.0, eta=0.4)
    rho_lsm_proj, _ = threshold_proj_filter.apply(rho_lsm)

    proj_filter = ProjectionFilter(beta=10.0)
    rho_simp_proj, _ = proj_filter.apply(rho_simp)

    # Missing SIMP distance filter in the compare path is the major cause of difference in complaince of history 
    J_simp = compute_compliance(
        mat=mat,
        msh=msh,
        V0=V0,
        V2=V2,
        bcs=bcs,
        ds_load=ds_load,
        rho=rho_simp,
        penalty=3.5,
        rho_min=1e-3,
        rho_max=1.0,
    )
    J_simp_proj = compute_compliance(
        mat=mat,
        msh=msh,
        V0=V0,
        V2=V2,
        bcs=bcs,
        ds_load=ds_load,
        rho=rho_simp_proj,
        penalty=3.5,
        rho_min=1e-3,
        rho_max=1.0,
    )
    J_lsm = compute_compliance(
        mat=mat,
        msh=msh,
        V0=V0,
        V2=V2,
        bcs=bcs,
        ds_load=ds_load,
        rho=rho_lsm_proj,
        penalty=3.5,
        rho_min=1e-3,
        rho_max=1.0 - 1e-3,
    )

    simp_first, simp_last = read_history_bounds(simp_history_path)
    lsm_first, lsm_last = read_history_bounds(lsm_history_path)

    if msh.comm.rank == 0:
        print(f"SIMP density path: {simp_density_path}")
        print(f"DBLSM density path: {lsm_density_path}")
        print(f"J (SIMP density): {J_simp:.6e}")
        print(f"J (SIMP + proj filter): {J_simp_proj:.6e}")
        print(f"J (DBLSM density): {J_lsm:.6e}")
        print(f"SIMP history J first/last: {simp_first} -> {simp_last}")
        print(f"DBLSM history J first/last: {lsm_first} -> {lsm_last}")


if __name__ == "__main__":
    main()
