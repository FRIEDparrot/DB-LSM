import os
from mbb_beam_problem import MBBDensityLSMProblem
from cellgen.problems import DensityLevelSetOptimProblemConfig
from cellgen.drivers import DensityLSMDriverConfig

os.chdir(os.path.dirname(__file__))

def main():
    config = DensityLevelSetOptimProblemConfig(
        vol_frac=0.4,
        max_iterations=100,
        backend_type="oc",
        penalty=3.0,
        density_reinit_interval=10,
        result_dir="density_lsm_results_100_radius_1.5",
        density_filter_radius=1.5, 
    )
    problem = MBBDensityLSMProblem(config=config)
    print("Begin MBB beam optimization")

    drv_cfg = DensityLSMDriverConfig()
    problem.solve(driver_config=drv_cfg)
    print("End MBB beam optimization")

if __name__ == "__main__":
    main()