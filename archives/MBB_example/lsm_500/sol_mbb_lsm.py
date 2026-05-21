from cellgen import LevelSetProblemConfig
from demos.mbb_beam.mbb_beam_LSM import MBBBeamLSMProblem
import faulthandler 

faulthandler.enable()

def main():
    import os
    os.chdir(os.path.dirname(__file__))
    config = LevelSetProblemConfig(
        vol_frac=0.4,
        max_iterations=500,
        velocity_factor=2.0,
        result_dir="level_set_optim_results/mbb_beam/",
        apply_allenChain_filter=True,
        allenChain_filter_dt=0.05,
        allenChain_filter_mobility=0.25,
        mu_lsm=1.0,
        volume_penalty=100.0,
        use_hilbertian_extension=True,
        save_levelset_image=True,
        save_frequency=10,
        reinit_interval=1,
    )
    problem = MBBBeamLSMProblem(config)
    problem.solve()

if __name__ == "__main__":
    main()
