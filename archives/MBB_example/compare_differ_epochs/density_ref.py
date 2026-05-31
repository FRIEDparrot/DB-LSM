import os
from demos.mbb_beam.mbb_beam_DBSLM import MBBDensityLSMProblem
from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig

os.chdir(os.path.dirname(__file__))

def main():
    for iterations in [100]:
        config = DensityLSMProblemConfig(
            vol_frac=0.4,
            max_iterations=iterations,
            use_HJ_steps=False,
            backend_type="oc",
            penalty=3.0,
            density_reinit_interval=10,
            result_dir="dblsm_density_{}".format(iterations),
            density_filter_radius=3.0,
            velocity_factor=0.5,
        )
        problem = MBBDensityLSMProblem(
            config=config,
        )
        print("Begin MBB beam optimization")

        drv_cfg = DensityLSMDriverConfig()
        problem.solve(driver_config=drv_cfg)
        print("End MBB beam optimization")

if __name__ == "__main__":
    main()