from dolfinx import fem, io
import numpy as np 
import os 
import ufl

from cellgen import DensityLSMBestResult, ODELSMResult, LinearSolver
from cellgen.mechanics import (
    strain, stress_e, effective_lame_params, 
    strain_energy, strain_energy_density, effective_strain_energy
)
from cellgen.filters import DistanceBasedFilter
from cellgen.benchmarks import initialize_alcoa_bracket_3d
from cellgen.postprocessing import consist_density
from cellgen.utils import min_mesh_size, heaviside

os.chdir(os.path.dirname(__file__))

"""
Compute the final compliance for the Alcoa airplane beam case. 
"""

alcoa_bracket_odelsm_result = "./alcoa_bracket_3d_odelsm_best_result.npy"
alcoa_bracket_dblsm_result = "./dblsm_best_result.npy"

mat, msh, V0, V1, V2, phi0, bcs, body_force, dx_load, design_mask = initialize_alcoa_bracket_3d()

u = ufl.TrialFunction(V2)
v = ufl.TestFunction(V2)
eps_u = strain(u)
eps_v = strain(v)

_mu = fem.Function(V0)
_lmbda = fem.Function(V0)
sigma_u = stress_e(mu=_mu, lmbda=_lmbda, epsilon=eps_u)
a = ufl.inner(sigma_u, eps_v) * ufl.dx
L = ufl.inner(body_force, v) * dx_load
_L_form = fem.form(L)
_solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)
    
# load the density field 
def main():
    loaded_dblsm_result = np.load(alcoa_bracket_dblsm_result, allow_pickle=True) 
    db_res : DensityLSMBestResult = loaded_dblsm_result.item() 
    
    loaded_odelsm_result = np.load(alcoa_bracket_odelsm_result, allow_pickle=True)
    odelsm_res : ODELSMResult = loaded_odelsm_result.item()

    h_min = min_mesh_size(msh)
    density_filter = DistanceBasedFilter(
        msh=msh,
        rmin=1.5 * h_min,
    )
    rho_db = consist_density(
        rho=db_res.rho,    
        vol_frac=0.15,
        density_filter=density_filter,
        design_mask=design_mask,
        filter_type="tpf"
    )
    rho_db_fn = fem.Function(V0)
    rho_db_fn.x.array[:] = rho_db

    rho_od = consist_density(
        rho=odelsm_res.rho,    
        vol_frac=0.15,
        density_filter=density_filter,
        design_mask=design_mask,
        filter_type="pf"
    )
    rho_od_fn = fem.Function(V0)
    rho_db_fn.name = "rho_db"
    rho_od_fn.x.array[:] = rho_od
    rho_od_fn.name = "rho_od"

    with io.XDMFFile(msh.comm, "alcoa_bracket_3d_final_compliance_density.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(rho_db_fn)
        xdmf.write_function(rho_od_fn)

    J_db = compute_strain_energy(rho_db_fn)
    print(f"DBLSM compliance: {J_db:.4e}")

    J_od = compute_strain_energy(rho_od_fn)
    print(f"ODELSM compliance: {J_od:.4e}")

def compute_strain_energy(rho: fem.Function) -> float:
    mu_arr, lmbda_arr = effective_lame_params(E=mat.E, nu=mat.nu, rho=rho.x.array, rho_min=1e-3)
    _mu.x.array[:] = mu_arr
    _lmbda.x.array[:] = lmbda_arr
    u_sol = fem.Function(V2)
    _solver.solve(L_form=_L_form, u=u_sol)
    
    energy_expr = strain_energy(
        _mu, _lmbda, u_sol, u_sol  # use the effective lmbda and mu here to compute the result.
    )
    energy_form = fem.form(0.5 * energy_expr)
    J = fem.assemble_scalar(
        energy_form,
    )
    return J

if __name__ == "__main__":
    main()