from dolfinx import fem, io
import numpy as np 
import os

from cellgen import DensityLSMBestResult, ODELSMResult, SIMPOptimProblemConfig
from cellgen.filters import DistanceBasedFilter
from cellgen.postprocessing import final_structural_strain_energy
from cellgen.utils import volume_fraction_phi

# import some problem
from demos.alcoa_aerocraft_bracket import AlcoaBracketSIMPProblem

os.chdir(os.path.dirname(__file__))

"""
Compute the final compliance for the Alcoa airplane beam case. 
"""

alcoa_bracket_simp_result = "./alcoa_bracket_3d_simp_vf_20/alcoa_bracket_3d_simp_vf_20_density_results.npy"
alcoa_bracket_odelsm_result = "./alcoa_bracket_3d_odelsm_vf_20/alcoa_bracket_3d_odelsm_best_result.npy"
alcoa_bracket_dblsm_result = "./alcoa_beam_dblsm_vf_20_output/dblsm_best_result.npy"

problem = AlcoaBracketSIMPProblem(
    config=SIMPOptimProblemConfig(
        vol_frac=0.15,
    )
)
density_filter = DistanceBasedFilter(
    msh=problem.msh,
    rmin=1.5 * problem.h_min,
)

msh = problem.msh
V0 = problem.V0
V1 = fem.functionspace(msh, ("CG", 1))
design_mask = problem.design_mask

# load the density field 
def main():
    rho_sn  = np.load(alcoa_bracket_simp_result, allow_pickle=True)
    
    loaded_dblsm_result = np.load(alcoa_bracket_dblsm_result, allow_pickle=True) 
    db_res : DensityLSMBestResult = loaded_dblsm_result.item()

    loaded_odelsm_result = np.load(alcoa_bracket_odelsm_result, allow_pickle=True)
    odelsm_res : ODELSMResult = loaded_odelsm_result.item()
    
    
    rho_sn_fn = fem.Function(V0)
    rho_sn_fn.x.array[:] = rho_sn
    rho_sn_fn.name = "rho_sn"

    J_sn = final_structural_strain_energy(rho_sn_fn, problem, density_filter, design_mask=design_mask)
    print(f"SIMP compliance: {J_sn:.4e}")
    print(f"SIMP solid_frac:", np.mean(rho_sn_fn.x.array[design_mask] > 0.5))
     
    rho_db = db_res.rho
    rho_db_fn = fem.Function(V0)
    rho_db_fn.x.array[:] = rho_db
    rho_db_fn.name = "rho_db"

    phi_db_fn = fem.Function(V1)
    phi_db_fn.x.array[:] = db_res.phi
    phi_db_fn.name = "phi_db"

    J_db = final_structural_strain_energy(rho_db_fn, problem, density_filter, design_mask=design_mask)
    print(f"DBLSM compliance: {J_db:.4e}")
    print(f"DBLSM iteration number:", db_res.iter_num)
    print(f"DBLSM solid_frac:", db_res.solid_frac)
    print(f"DBLSM solid_frac_phi:", volume_fraction_phi(msh, phi_db_fn, elem_mask=design_mask))

    rho_od = odelsm_res.rho
    rho_od_fn = fem.Function(V0)
    rho_od_fn.x.array[:] = rho_od
    rho_od_fn.name = "rho_od"

    phi_od_fn = fem.Function(V1)
    phi_od_fn.x.array[:] = odelsm_res.phi
    phi_od_fn.name = "phi_od"

    J_od = final_structural_strain_energy(rho_od_fn, problem, density_filter, design_mask=design_mask)
    print(f"ODELSM compliance: {J_od:.4e}") 
    print(f"ODELSM solid_frac:", odelsm_res.solid_frac)
    print(f"ODELSM solid_frac_phi:", volume_fraction_phi(msh, phi_od_fn, elem_mask=design_mask))

    with io.XDMFFile(msh.comm, "alcoa_bracket_3d_final_compliance_density.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(rho_sn_fn)
        xdmf.write_function(rho_db_fn)
        xdmf.write_function(rho_od_fn)


if __name__ == "__main__":
    main()