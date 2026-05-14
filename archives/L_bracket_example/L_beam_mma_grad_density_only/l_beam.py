import os

from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig
from demos.L_bracket.lbeam_DBLSM import LBEAMDensityLSMProblem

os.chdir(os.path.dirname(__file__))

def main():
    config = DensityLSMProblemConfig(
        vol_frac=0.4,
        max_iterations=70,
        use_HJ_steps=False,
        backend_type="mma-bridged", 
        penalty=3.0,
        density_reinit_interval=10,
        result_dir="density_lsm_results",
        density_filter_radius=1.5,
    )
    problem = LBEAMDensityLSMProblem(config=config)
    print("Begin MBB beam optimization")

    drv_cfg = DensityLSMDriverConfig()
    problem.solve(driver_config=drv_cfg)
    print("End MBB beam optimization")

if __name__ == "__main__":
    main()