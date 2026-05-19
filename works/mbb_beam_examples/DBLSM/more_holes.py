import os
from archives.L_bracket_example.mbb_beam.mbb_beam_DBSLM import MBBDensityLSMProblem
from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig

os.chdir(os.path.dirname(__file__))

def main():
    config = DensityLSMProblemConfig(
        vol_frac=0.4,
        max_iterations=50,
        use_HJ_steps=False,
        backend_type="oc",
        penalty=3.0,
        density_reinit_interval=10,
        result_dir="density_lsm_results",
        density_filter_radius=1.5,
    )
    problem = MBBDensityLSMProblem(
        config=config, L=4.0, H = 1.0,
        elx=100, ely=25, hole_x=8, hole_y=3,
    )
    print("Begin MBB beam optimization")

    drv_cfg = DensityLSMDriverConfig()
    problem.solve(driver_config=drv_cfg)
    print("End MBB beam optimization")

if __name__ == "__main__":
    main()