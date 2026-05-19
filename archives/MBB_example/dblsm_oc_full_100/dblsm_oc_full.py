import os
from archives.L_bracket_example.mbb_beam.mbb_beam_DBSLM import MBBDensityLSMProblem
from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig

os.chdir(os.path.dirname(__file__))

def main():
    print("Begin MBB beam optimization")
    for radius in [1.5, 3.0]:    # 
        config = DensityLSMProblemConfig(
            vol_frac=0.4,
            max_iterations=100,
            backend_type="oc",
            penalty=3.0,
            density_reinit_interval=10,
            result_dir=f"results_newHJ_100_epoch",
            result_filename=f"density_result_r{radius}.xdmf",
            history_filename=f"filter_radius_history_r{radius}.csv",
            density_filter_radius=radius,
        )
        problem = MBBDensityLSMProblem(config=config)
        drv_cfg = DensityLSMDriverConfig()
        problem.solve(driver_config=drv_cfg)
    print("End MBB beam optimization")

if __name__ == "__main__":
    main()
