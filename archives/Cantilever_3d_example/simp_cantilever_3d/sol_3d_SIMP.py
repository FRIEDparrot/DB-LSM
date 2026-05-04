from cellgen.problems import SIMPOptimProblemConfig
from demos.cantilever_3d.cantelever_3d_SIMP import Cantilever3dSIMPProblem

import os

os.chdir(os.path.dirname(__file__))

def main():
    cfg = SIMPOptimProblemConfig(
        vol_frac=0.25,
        penalty=3.5,
        max_iterations=100,
        result_dir="simp_oc_3d"
    )
    print("making pre-computations, this may take a while...")
    problem = Cantilever3dSIMPProblem(cfg)
    print("starting optimization...")
    problem.solve()

if __name__ == "__main__":
    main()
