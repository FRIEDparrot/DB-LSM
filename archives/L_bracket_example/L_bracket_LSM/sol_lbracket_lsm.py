from cellgen import LevelSetProblemConfig
from demos.L_bracket import LBEAMLSMProblem

def main():
    import os
    os.chdir(os.path.dirname(__file__))
    config = LevelSetProblemConfig(
        vol_frac=0.4,
        max_iterations=200,
        velocity_factor=3.0,
        result_dir="level_set_optim_results/L_bracket/",
        apply_allenChain_filter=True,
        allenChain_filter_dt=0.1,
        allenChain_filter_mobility=0.25,
        mu_lsm=1.0,
        volume_penalty=10.0,
        use_hilbertian_extension=True,
        save_levelset_image=True,
        save_frequency=10,
        reinit_interval=1,
        store_final_result=True,
    )
    problem = LBEAMLSMProblem(config)
    problem.solve()

if __name__ == "__main__":
    main()