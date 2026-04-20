import os
from demos.mbb_beam.mbb_beam_DBSLM import MBBDensityLSMProblem
from cellgen.problems import DensityLevelSetOptimProblemConfig
from cellgen.drivers import DensityLSMDriverConfig

os.chdir(os.path.dirname(__file__))

def main():
    config = DensityLevelSetOptimProblemConfig(
        vol_frac=0.4,
        max_iterations=100,
        use_HJ_steps=False,
        backend_type="mma-bridged",
        penalty=3.0,
        density_reinit_interval=10,
        result_dir="density_bridged-lowerforce",
        density_filter_radius=3.0,
    )
    problem = MBBDensityLSMProblem(config=config, L=3.0, H=1.0, hole_x=3, hole_y=1, radius=0.1, elx=150, ely=50)
    print("Begin MBB beam optimization")
    
    drv_cfg = DensityLSMDriverConfig()
    problem.solve(driver_config=drv_cfg)
    print("End MBB beam optimization")

if __name__ == "__main__":
    main()