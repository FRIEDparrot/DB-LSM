from cellgen.problems.simp_problem import SIMPOptimProblemConfig
from demos.cantilever_beam.catilever_SIMP import CantileverSIMPProblem
import os

os.chdir(os.path.dirname(__file__))

def beam_problem():
    config = SIMPOptimProblemConfig(
        vol_frac=0.4,
        max_iterations=50,
        result_filename="simp_result.xdmf",
        backend="oc",
        store_density_results=True,
        filter_radius=3.0,
        use_proj_filter=True,
        proj_beta=3.0,
    )
    problem = CantileverSIMPProblem(config=config)
    result = problem.solve()
    print(result)

if __name__ == "__main__":
    beam_problem()
