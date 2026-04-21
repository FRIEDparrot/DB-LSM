import os
from demos.mbb_beam.mbb_beam_DBSLM import MBBDensityLSMProblem
from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig

os.chdir(os.path.dirname(__file__))

"""
Compare the solution of an MBB beam with and without nucleation
"""

def main():
    for hole_nuc in [False, True]:
        appendix="with_nuc" if hole_nuc else "without_nuc"
        config = DensityLSMProblemConfig(
            vol_frac=0.4,
            max_iterations=100,
            use_HJ_steps=False,
            backend_type="oc",
            density_filter_radius=1.5,
            result_dir="mbb_results_" + appendix,
        )
        drv_cfg = DensityLSMDriverConfig(
            hole_nucleation=hole_nuc,
        )
        problem = MBBDensityLSMProblem(
            config=config, hole_x=0, hole_y=0,
        )
        print("Begin MBB beam optimization")
        problem.solve(driver_config=drv_cfg)

if __name__ == "__main__":
    main()
