import os

from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig
from demos.L_bracket.lbeam_DBLSM import LBEAMDensityLSMProblem

os.chdir(os.path.dirname(__file__))

def main():
    for max_iterations in [10, 15, 20, 25]: # [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:   #
        config = DensityLSMProblemConfig(
            vol_frac=0.4,
            max_iterations=max_iterations,
            use_HJ_steps=True,
            backend_type="oc",
            penalty=3.0,
            density_reinit_interval=10,
            result_dir=f"oc_iter_{max_iterations}",
            density_filter_radius=1.5,
        )
        problem = LBEAMDensityLSMProblem(config=config)
        print("Begin L Bracket optimization")

        drv_cfg = DensityLSMDriverConfig()
        problem.solve(driver_config=drv_cfg)
        print("End  L Bracket optimization")

if __name__ == "__main__":
    main()