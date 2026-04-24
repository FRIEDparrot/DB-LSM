from demos.cantilever_beam.cantilever_DBLSM import CantileverDBLSMProblem
from cellgen.drivers import DensityLSMDriverConfig
from cellgen.problems import (
    DensityLSMProblemConfig
)
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

def main():
    config = DensityLSMProblemConfig(
        vol_frac=0.4,
        max_iterations=50,
        penalty=3.0,
        use_HJ_steps=False,
        density_reinit_interval=10,
        level_set_reinit_interval=3,
        heuristic_prop=0.35,
        backend_type="mma",
        rho_min=1e-3,
        rho_max=1.0 - 1e-3,
        apply_density_filter=True,
        apply_proj_filter=True,
        result_dir="density_mma_results/",
        result_filename="density_lsm_optim.xdmf",
    )
    problem = CantileverDBLSMProblem(hole_x=6, hole_y=4, cond="holes", elx=100, ely=50, config=config)
    print("Begin Density-Based level set optimization")
    drv_config = DensityLSMDriverConfig(
        hole_nucleation=False,
    )
    problem.solve(driver_config=drv_config)

if __name__ == "__main__":
    main()
