from cellgen.drivers import DensityLSMDriverConfig
from cellgen.problems import DensityLSMProblemConfig
from demos.cantilever_3d.cantilever_3d_DBLSM import (
    Cantilever3dDBLSMProblem,
)
import os
os.chdir(os.path.dirname(__file__))

def main():
    config = DensityLSMProblemConfig(
        vol_frac=0.3,
        max_iterations=50,
        use_HJ_steps=False,
        backend_type="mma-bridged",
        penalty=3.5,
        density_reinit_interval=10,
        result_dir=f"results_mma_bridged_100_epoch",
        result_filename=f"density_3d_result.xdmf",
        history_filename=f"dblsm_3d_history.csv",
        mma_auxiliary_penalty=1e8,  # larger penalty to ensure the volume constraint is satisfied
        mma_log_constraint=True,
    )
    drv_config = DensityLSMDriverConfig()
    print("Starting optimization...")
    problem = Cantilever3dDBLSMProblem(config=config)
    print("Problem initialized. Starting solver...")
    problem.solve(driver_config=drv_config)

if __name__ == "__main__":
    main()