from cellgen import DensityLSMProblemConfig
from demos.alcoa_aerocraft_bracket import AlcoaBracketDBLSMProblem

def main():
    import os 
    os.chdir(os.path.dirname(__file__)) 
    vol_frac = 0.20
    vf_str = str(int(vol_frac * 100))
    config = DensityLSMProblemConfig(
        vol_frac=vol_frac,
        max_iterations=100,
        backend_type="mma-bridged",
        result_dir=f"./alcoa_beam_dblsm_vf_{vf_str}_output",
        norm_factor=3.0,
        density_iteration_prop=0.5,  # better global explorations
        heuristic_prop=0.3,  # level-set-prop = 0.2 
        mma_auxiliary_penalty=1e8,   # higher penalty for the 3D problem 
        volume_penalty=1e4,  # higher penalty for the 3D problem
        density_filter_radius=1.5,
        store_best_result=True,
        start_best_sample_iter=5,
        rho_min=1e-8,   # avoid shadow ersatz material effect 
    )
    problem = AlcoaBracketDBLSMProblem(config)
    problem.solve()

if __name__ == "__main__":  
    main()
