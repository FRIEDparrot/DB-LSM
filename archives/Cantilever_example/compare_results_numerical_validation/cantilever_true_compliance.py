from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem

from cellgen import SIMPOptimProblemConfig
from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.mechanics import effective_lame_params, strain, strain_energy, stress_e
from cellgen.utils import heaviside, solve_linear_problem

from archives.utils import (
    heaviside_density_from_phi,
    load_saved_result,
    threshold_simp_density,
    compute_extracted_compliance,
)
from demos.cantilever_beam import CantileverSIMPProblem

REPO_ROOT = Path(__file__).resolve().parents[3]

simp_result = REPO_ROOT / "archives/Cantilever_example/simp_oc/simp_results/simp_density.npy"
simp_mma_result = REPO_ROOT / "archives/Cantilever_example/simp_mma/simp_results/simp_density.npy"
dblsm_elem_result = REPO_ROOT / "archives/Cantilever_example/dblsm_oc_density_only/results/dblsm_best_result.npy"
dblsm_grad_result = REPO_ROOT / "archives/Cantilever_example/dblsm_mma_drv_trans_density/mma_bridged/dblsm_best_result.npy"
lsm_result = REPO_ROOT / "archives/Cantilever_example/levelset_method/level_set_optim_results/level_set_final_result.npy"

p = CantileverSIMPProblem(
    config=SIMPOptimProblemConfig(
        vol_frac=0.4,
    )
)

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
    simp_mma_density = load_saved_result(simp_mma_result)
    dblsm_elem = load_saved_result(dblsm_elem_result)
    dblsm_grad = load_saved_result(dblsm_grad_result)
    lsm_final = load_saved_result(lsm_result)

    extracted_fields = {
        "simp_oc": threshold_simp_density(V0, simp_density),
        "simp_mma": threshold_simp_density(V0, simp_mma_density),
        "dblsm_oc": heaviside_density_from_phi(V0, V1, dblsm_elem.phi),
        "dblsm_mma": heaviside_density_from_phi(V0, V1, dblsm_grad.phi),
        "lsm": heaviside_density_from_phi(V0, V1, lsm_final.phi),
    }

    energies = {
        name: compute_extracted_compliance(p, rho.x.array)
        for name, rho in extracted_fields.items()
    }

    if msh.comm.rank == 0:
        for name, energy in energies.items():
            print(f"{name}: extracted strain energy = {energy:.6e}")


if __name__ == "__main__":
    main()
