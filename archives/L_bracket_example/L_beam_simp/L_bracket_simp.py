import os

from cellgen.problems import SIMPOptimProblemConfig
from demos.L_bracket.lbeam_SIMP import LBEAMSIMPProblem

os.chdir(os.path.dirname(__file__))

def main():
    for r in [1.5]: # , 3.0
        config = SIMPOptimProblemConfig(
            vol_frac=0.4,
            penalty=3.0,
            max_iterations=50,
            filter_radius=3.0,
            result_dir=f"simp_results_r{r}"
        )
        problem = LBEAMSIMPProblem(config=config)
        print("Begin L bracket optimization")

        problem.solve()
        print("End L bracket optimization")

if __name__ == "__main__":
    main()