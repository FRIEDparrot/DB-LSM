from dolfinx import fem, mesh, io, plot
import numpy as np 
import ufl
import os 
os.chdir(os.path.dirname(__file__)) 

from cellgen import SIMPOptimProblemConfig
from cellgen.mechanics import effective_lame_params
from cellgen.benchmarks import initialize_L_bracket
from cellgen.interfaces import DensityDisplacementInterface
from cellgen.mechanics import effective_lame_params, strain, strain_energy, stress_e
from cellgen.utils import solve_linear_problem
from archives.utils import (
    function_from_array,
    threshold_simp_density,
    compute_extracted_compliance,
)

from demos.L_bracket import LBEAMSIMPProblem


p = LBEAMSIMPProblem(config=SIMPOptimProblemConfig(vol_frac=0.4))
msh = p.msh
V0 = fem.functionspace(msh, ("DG", 0))
rho = np.load("./simp_results_r3_0.npy")

rho_fn = fem.Function(V0)
rho_fn.name = "rho_fn"
rho_fn.x.array[:] = rho

rho_fn_new = threshold_simp_density(V0, rho_fn.x.array, design_mask=p.design_mask)  # this is the broken extraction 
rho_fn_new.name = "rho_fn_new"

with io.XDMFFile(msh.comm, "effective_lame_params.xdmf", "w") as xdmf:
    xdmf.write_mesh(msh)
    xdmf.write_function(rho_fn)
    xdmf.write_function(rho_fn_new)

J1 = compute_extracted_compliance(p, rho_fn.x.array, rho_min=1e-3)
print("Compliance from effective Lame params: ", J1)

J2 = compute_extracted_compliance(p, rho_fn.x.array, rho_min=1e-8)
print("Compliance from effective Lame params with lower rho_min: ", J2)

J3 = compute_extracted_compliance(p, rho_fn_new.x.array, rho_min=1e-3)
print("Compliance from effective Lame params with thresholded density: ", J3)

J4 = compute_extracted_compliance(p, rho_fn_new.x.array, rho_min=1e-8) 
print("Compliance from effective Lame params with thresholded density and lower rho_min: ", J4)