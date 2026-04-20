import os
from cellgen.problems import SIMPOptimProblemConfig
from demos.mbb_beam.mbb_beam_SIMP import MBBSIMPProblem

os.chdir(os.path.dirname(os.path.realpath(__file__)))

if __name__ == "__main__":
    config = SIMPOptimProblemConfig(
        vol_frac=0.4,
        max_iterations=50,
        filter_radius=1.5,
        result_filename="mbb_simp_results_r3.0/simp_result.xdmf",
        penalty=3.0,
    )
    problem = MBBSIMPProblem(config=config)
    print("Begin MBB beam optimization")

    problem.solve()
    print("End MBB beam optimization")
