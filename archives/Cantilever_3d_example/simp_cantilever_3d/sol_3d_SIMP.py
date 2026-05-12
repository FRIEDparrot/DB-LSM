from cellgen.problems import SIMPOptimProblemConfig
from demos.cantilever_3d.cantilever_3d_SIMP import Cantilever3dSIMPProblem
from pyinstrument import Profiler
import os

os.chdir(os.path.dirname(__file__))

def main():
    cfg = SIMPOptimProblemConfig(
        vol_frac=0.4,
        penalty=3.5,
        max_iterations=1,
        result_dir="simp_oc_3d"
    )
    print("making pre-computations, this may take a while...")
    profiler = Profiler()
    profiler.start()
    problem = Cantilever3dSIMPProblem(cfg)
    profiler.stop()

    with open("3D_cantilever_init.html", "w") as f:
        f.write(profiler.output_html())

    print("starting optimization...")
    # problem.solve()

if __name__ == "__main__":
    main()
