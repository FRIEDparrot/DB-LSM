from dolfinx import fem
import numpy as np
import ufl

from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.filters import ThresholdProjectionFilter
from cellgen.mechanics import strain, stress_e, effective_lame_params
from cellgen.top import level_set_to_density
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


def compute_j_simp(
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
    rho_filtered = rho
    rho_proj = rho_filtered
    mu, lmbda = effective_lame_params(
        E=mat.E,
        nu=mat.nu,
        rho=rho_proj,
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

    rho_p = rho_min + (1.0 - rho_min) * rho_proj ** penalty
    J_cell_penalized = rho_p * J_cell
    return float(np.sum(J_cell_penalized))


def compute_j_density_lsm(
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
    rho_filtered = rho
    proj_filter = ThresholdProjectionFilter(beta=8.0, eta=0.5)
    rho_proj, _ = proj_filter.apply(rho_filtered)
    mu, lmbda = effective_lame_params(
        E=mat.E,
        nu=mat.nu,
        rho=rho_proj,
        penalty=penalty,
        rho_min=rho_min,
        rho_max=rho_max,
    )
    mu_func = fem.Function(V0)
    mu_func.x.array[:] = mu
    lmbda_func = fem.Function(V0)
    lmbda_func.x.array[:] = lmbda
    u = compute_displacement(msh, V2, bcs, ds_load, mu_func, lmbda_func)

    eps_u = strain(u)
    sgm_u0 = stress_e(mu=mat.mu, lmbda=mat.lmbda, epsilon=eps_u)
    v = ufl.TestFunction(V0)
    J_expr = ufl.inner(sgm_u0, eps_u) * v * ufl.dx
    J_i = fem.assemble_vector(fem.form(J_expr))
    J_cell = J_i.array

    rho_penal = rho_min + (1.0 - rho_min) * rho_proj ** penalty
    J_cell_penalized = rho_penal * J_cell
    return float(J_cell_penalized.sum())


if __name__ == "__main__":
    mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example_mid(
        L=1.0,
        H=0.5,
        elx=100,
        ely=50,
        hole_x=6,
        hole_y=4,
    )
    V0 = fem.functionspace(msh, ("DG", 0))
    rho_func, _, _ = level_set_to_density(
        phi=phi0,
        V_rho=V0,
        vol_frac=0.4,
        rho_min=1e-3,
        rho_max=1.0,
        tol=1e-5,
    )
    rho = rho_func.x.array.copy()
    penalty = 3.0
    rho_min = 1e-3
    rho_max = 1.0

    J_simp = compute_j_simp(
        mat=mat,
        msh=msh,
        V0=V0,
        V2=V2,
        bcs=bcs,
        ds_load=ds_load,
        rho=rho,
        penalty=penalty,
        rho_min=rho_min,
        rho_max=rho_max,
    )
    J_density_lsm = compute_j_density_lsm(
        mat=mat,
        msh=msh,
        V0=V0,
        V2=V2,
        bcs=bcs,
        ds_load=ds_load,
        rho=rho,
        penalty=penalty,
        rho_min=rho_min,
        rho_max=rho_max,
    )

    if msh.comm.rank == 0:
        diff = abs(J_simp - J_density_lsm)
        print(f"J (SIMP): {J_simp:.6e}")
        print(f"J (Density-LSM): {J_density_lsm:.6e}")
        print(f"|J_simp - J_density_lsm|: {diff:.6e}")
