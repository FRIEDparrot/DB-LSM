from demos.cantilever_beam.cantilever_DBLSM import CantileverDBLSMProblem
from cellgen.drivers import DensityLSMDriverConfig
from cellgen.problems import (
    DensityLevelSetOptimProblemConfig
)
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

def main():
    config = DensityLevelSetOptimProblemConfig(
        vol_frac=0.4,
        max_iterations=50,
        use_HJ_steps=True,
        penalty=3.0,
        beta_init=10,
        beta_second=100,
        beta_max=100,
        density_reinit_interval=10,
        level_set_reinit_interval=3,
        density_iteration_prop=0.5,
        heuristic_prop=0.3,
        backend_type="mma-bridged",
        rho_min=1e-3,
        rho_max=1.0 - 1e-3,
        apply_density_filter=True,
        density_filter_radius=1.5,
        apply_proj_filter=True,
        result_dir="mma_bridged2/",
        result_filename="density_lsm_optim.xdmf",
    )
    problem = CantileverDBLSMProblem(hole_x=6, hole_y=4, elx=100, ely=50, config=config)
    print("Begin Density-Based level set optimization")
    drv_config = DensityLSMDriverConfig(
        hole_nucleation=False,
    )
    problem.solve(driver_config=drv_config)

if __name__ == "__main__":
    main()
