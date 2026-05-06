import os

from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig
from demos.l_beam.lbeam_DBLSM import LBEAMDensityLSMProblem

os.chdir(os.path.dirname(__file__))

def main():
    for max_iterations in [40, 60, 80]: # [20, 30, 50, 70, 100]:   #
        config = DensityLSMProblemConfig(
            vol_frac=0.4,
            max_iterations=max_iterations,
            use_HJ_steps=True,
            backend_type="mma-bridged",
            penalty=3.0,
            density_reinit_interval=10,
            result_dir=f"mma_bridged_iter_{max_iterations}",
            density_filter_radius=1.5,
        )
        problem = LBEAMDensityLSMProblem(config=config)
        print("Begin L Bracket optimization")

        drv_cfg = DensityLSMDriverConfig()
        problem.solve(driver_config=drv_cfg)
        print("End  L Bracket optimization")

if __name__ == "__main__":
    main()