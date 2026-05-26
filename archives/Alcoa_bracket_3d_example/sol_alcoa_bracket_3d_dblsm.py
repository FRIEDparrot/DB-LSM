from cellgen import DensityLSMProblemConfig
from demos.alcoa_aerocraft_bracket import AlcoaBracketDBLSMProblem

def main():
    import os 
    os.chdir(os.path.dirname(__file__))
    config = DensityLSMProblemConfig(
        vol_frac=0.15,
        max_iterations=150,
        backend_type="mma-bridged",
        result_dir="./alcoa_beam_dblsm_output",
        norm_factor=3.0,
        mma_auxiliary_penalty=2e7,  # higher penalty for the 3D problem 
        volume_penalty=1e4,  # higher penalty for the 3D problem
    )
    problem = AlcoaBracketDBLSMProblem(config)
    problem.solve()

if __name__ == "__main__":
    main()
