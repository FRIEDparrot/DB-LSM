import os
from cellgen.problems import SIMPOptimProblemConfig
from demos.mbb_beam.mbb_beam_SIMP import MBBSIMPProblem
from pyinstrument import Profiler

os.chdir(os.path.dirname(os.path.realpath(__file__)))

if __name__ == "__main__":
    config = SIMPOptimProblemConfig(
        vol_frac=0.4,
        max_iterations=1,
        filter_radius=1.5,
        result_filename="mbb_simp_results_r3.0.xdmf",
        penalty=3.0,
    )
    problem = MBBSIMPProblem(config=config)
    print("Begin MBB beam optimization")

    profiler = Profiler()
    profiler.start()
    problem.solve()
    profiler.stop()
    with open("profile_simp_density.html", "w") as f:
        f.write(profiler.output_html())
        
    print("End MBB beam optimization")