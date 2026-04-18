from demos.cantilever_beam.catilever_SIMP import CantileverSIMPProblem
import os

os.chdir(os.path.dirname(__file__))


def beam_problem():
    problem = CantileverSIMPProblem()
    result = problem.solve()
    print(result)

if __name__ == "__main__":
    beam_problem()
