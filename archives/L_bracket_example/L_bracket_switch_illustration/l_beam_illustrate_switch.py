import os

from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig
from demos.L_bracket.lbeam_DBLSM import LBEAMDensityLSMProblem

os.chdir(os.path.dirname(__file__))

def main():
    """
    Result with/ without 30% of HJ steps 
    """
    for max_iterations in [10, 20, 30, 40]:   #
        for use_HJ_steps in [True, False]: 
            addition_str = "with" if use_HJ_steps else "without"
            config = DensityLSMProblemConfig(
                vol_frac=0.4,
                max_iterations=max_iterations,
                use_HJ_steps=use_HJ_steps,
                velocity_factor=0.5,
                backend_type="oc",
                penalty=3.0,
                density_reinit_interval=10,
                result_dir=f"oc_iter_{max_iterations}_{addition_str}_HJ",
                density_filter_radius=1.5,
                density_iteration_prop=0.3,
                heuristic_prop=0.4,
                force_switch_threshold=0.7,
            )
            problem = LBEAMDensityLSMProblem(config=config)
            print("Begin L Bracket optimization")

            drv_cfg = DensityLSMDriverConfig()
            problem.solve(driver_config=drv_cfg)
            print("End  L Bracket optimization")

if __name__ == "__main__":
    main()