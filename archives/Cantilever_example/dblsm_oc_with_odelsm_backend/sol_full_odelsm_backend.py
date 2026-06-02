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
        use_HJ_steps=True,
        density_reinit_interval=10,
        backend_type="oc",
        rho_min=1e-3,
        density_filter_radius=1.5,  # here if we use 3, some structures will be broken.
        rho_max=1.0 - 1e-3,
        result_dir="results_dblsm/",
        result_filename="density_lsm_optim.xdmf",
        lsm_backend_type="odelsm",
        level_set_reinit_interval=1, # reinit every iteration to ensure odelsm is correct
        store_best_result=True,
    )
    problem = CantileverDBLSMProblem(config=config)
    print("Begin Density-Based level set optimization")
    drv_config = DensityLSMDriverConfig(
        hole_nucleation=False,
    )
    problem.solve(driver_config=drv_config)

if __name__ == "__main__":
    main()
