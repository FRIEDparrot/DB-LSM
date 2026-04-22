import os
from demos.mbb_beam.mbb_beam_DBSLM import MBBDensityLSMProblem
from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig

os.chdir(os.path.dirname(__file__))

def main():
    for iterations in [50, 75, 100, 150]:
        config = DensityLSMProblemConfig(
            vol_frac=0.4,
            max_iterations=iterations,
            use_HJ_steps=True,
            backend_type="oc",
            penalty=3.0,
            density_reinit_interval=10,
            result_dir="dblsm_it_{}".format(iterations),
            density_filter_radius=1.5,
        )
        problem = MBBDensityLSMProblem(
            config=config, L=1.5, H = 0.5,
            elx=100, ely=25, hole_x=4, hole_y=2,
        )
        print("Begin MBB beam optimization")

        drv_cfg = DensityLSMDriverConfig()
        problem.solve(driver_config=drv_cfg)
        print("End MBB beam optimization")

if __name__ == "__main__":
    main()