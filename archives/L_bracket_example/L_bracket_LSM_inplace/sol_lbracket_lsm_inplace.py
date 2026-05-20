import os

from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig
from demos.L_bracket.lbeam_DBLSM import LBEAMDensityLSMProblem

os.chdir(os.path.dirname(__file__))

def main():
    config = DensityLSMProblemConfig(
        vol_frac=0.4,
        max_iterations=200,
        use_HJ_steps=True,
        density_iteration_prop=0.0,
        heuristic_prop=0.0,
        force_switch_threshold=0.0,  # instantly switch to HJ steps 
        backend_type="mma-bridged",
        penalty=3.0,
        beta_init=100.0,
        beta_second=100.0,
        beta_max=100.0,
        density_reinit_interval=10,
        result_dir="lsm_results",
        density_filter_radius=1.5,
        apply_allen_chain_filter=True,
        allen_chain_filter_dt=0.05,
        allen_chain_filter_mobility=0.1,
        mu_lsm=1.0,
    )
    problem = LBEAMDensityLSMProblem(config=config)
    print("Begin L bracket optimization")

    drv_cfg = DensityLSMDriverConfig()
    problem.solve(driver_config=drv_cfg)
    print("End L bracket optimization")

if __name__ == "__main__":
    main()