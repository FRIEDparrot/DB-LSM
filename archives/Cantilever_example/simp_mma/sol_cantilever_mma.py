from cellgen.problems.simp_problem import SIMPOptimProblemConfig
from demos.cantilever_beam.catilever_SIMP import CantileverSIMPProblem
import os

os.chdir(os.path.dirname(__file__))

def beam_problem():
    config = SIMPOptimProblemConfig(
        vol_frac=0.4,
        max_iterations=100,
        result_filename="simp_result_opt_mma.xdmf",
        backend="mma",
        store_density_results=True,
        mma_move=0.2,  # consistent with OC 
    )
    problem = CantileverSIMPProblem(
        config=config,
    )
    result = problem.solve()
    print(result)

if __name__ == "__main__":
    beam_problem()
