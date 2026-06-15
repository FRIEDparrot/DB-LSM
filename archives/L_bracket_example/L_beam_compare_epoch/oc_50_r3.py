import os

from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig
from demos.L_bracket.lbeam_DBLSM import LBEAMDensityLSMProblem

os.chdir(os.path.dirname(__file__))

def main():
    for radius in [1.5, 3.0]:  #
        radius_str = str(radius).replace(".", "_")
        config = DensityLSMProblemConfig(
            vol_frac=0.4,
            max_iterations=50, 
            use_HJ_steps=True,
            backend_type="oc",
            penalty=3.0,
            density_reinit_interval=10,
            result_dir=f"oc_iter_50_r{radius_str}",
            density_filter_radius=3.0,
            store_best_result=True,
            strict_boundary_mask=False,
        )
        problem = LBEAMDensityLSMProblem(config=config)
        print("Begin L Bracket optimization")

        drv_cfg = DensityLSMDriverConfig()
        problem.solve(driver_config=drv_cfg)
        print("End  L Bracket optimization")

if __name__ == "__main__":
    main()