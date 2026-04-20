import os
from demos.mbb_beam.mbb_beam_DBSLM import MBBDensityLSMProblem
from cellgen.problems import DensityLevelSetOptimProblemConfig
from cellgen.drivers import DensityLSMDriverConfig

os.chdir(os.path.dirname(__file__))

def main():
    print("Begin MBB beam optimization")
    for radius in [3.0]:
        config = DensityLevelSetOptimProblemConfig(
            vol_frac=0.4,
            max_iterations=100,
            backend_type="oc",
            penalty=3.0,
            density_reinit_interval=10,
            result_dir=f"./filter_radius_cmp/radius_{radius}",
            density_filter_radius=radius,
        )
        problem = MBBDensityLSMProblem(config=config, elx=200, ely=50)
        drv_cfg = DensityLSMDriverConfig()
        problem.solve(driver_config=drv_cfg)
    print("End MBB beam optimization")

if __name__ == "__main__":
    main()
