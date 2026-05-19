import os
from archives.L_bracket_example.mbb_beam.mbb_beam_DBSLM import MBBDensityLSMProblem
from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig

os.chdir(os.path.dirname(__file__))

def main():
    config = DensityLSMProblemConfig(
        vol_frac=0.4,
        max_iterations=100,
        use_HJ_steps=False,
        backend_type="mma-bridged",
        penalty=3.0,
        density_reinit_interval=10,
        result_dir="mma_bridged",
        density_filter_radius=3.0,
    )
    problem = MBBDensityLSMProblem(config=config, L=1.5, H=0.5, hole_x=4, hole_y=2)
    print("Begin MBB beam optimization")
    
    drv_cfg = DensityLSMDriverConfig()
    problem.solve(driver_config=drv_cfg)
    print("End MBB beam optimization")

if __name__ == "__main__":
    main()