import os
from demos.mbb_beam.mbb_beam_DBSLM import MBBDensityLSMProblem
from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig

os.chdir(os.path.dirname(__file__))

"""
Compare the solution of an MBB beam with and without nucleation
"""

def main():
    config = DensityLSMProblemConfig(
        vol_frac=0.4,
        max_iterations=100,
        use_HJ_steps=True,
        backend_type="mma-bridged",
        density_filter_radius=3.0,   # this would be crucial for MBB beam example 
        result_dir="mbb_mma_with_nuc_full",
    )
    drv_cfg = DensityLSMDriverConfig(
        hole_nucleation=True,
        nucleation_factor=1.1, 
        nucleation_top_frac=0.1,
        use_early_stop=False,
    )
    problem = MBBDensityLSMProblem(
        config=config, hole_x=0, hole_y=0,
    )
    problem.solve(driver_config=drv_cfg)

if __name__ == "__main__":
    main()
