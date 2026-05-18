from cellgen import LevelSetProblemConfig
from demos.L_bracket import LBEAMLSMProblem
import faulthandler
faulthandler.enable()   # prints C stack trace on SEGV

def main():
    import os
    os.chdir(os.path.dirname(__file__))
    config = LevelSetProblemConfig(
        vol_frac=0.3,
        max_iterations=100,
        velocity_factor=0.5,
        result_dir="level_set_optim_results/L_bracket/",
        apply_allenChain_filter=True,
    )
    problem = LBEAMLSMProblem(config)
    problem.solve()

if __name__ == "__main__":
    main()