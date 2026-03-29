import pathlib
import sys
import numpy as np

from cellgen.optim.mma import MMAProblem


class QuadraticMMA(MMAProblem):
    def objective_function(self, x: np.ndarray):
        return np.sum((x - 0.5) ** 2)

def test_mma_solves_unconstrained_problem():
    x_min = np.zeros(3)
    x_max = np.ones(3)
    x0 = np.array([0.9, 0.2, 0.8])
    problem = QuadraticMMA()

    result = problem.step_forward(x0, x_min=x_min, x_max=x_max, max_iter=50, tol=1e-5)

    assert np.all(result >= x_min) and np.all(result <= x_max)
    assert np.linalg.norm(result - 0.5) < 0.15
    assert problem.objective_function(result) < problem.objective_function(x0)

def test_mma_reuse_solver_with_bounds_set_once():
    x_min = np.zeros(4)
    x_max = np.ones(4)
    problem = QuadraticMMA()

    first = problem.step_forward(np.array([0.8, 0.6, 0.7, 0.9]), x_min=x_min, x_max=x_max)
    second = problem.step_forward(np.array([0.1, 0.2, 0.3, 0.4]))

    for res in (first, second):
        assert np.all(res >= x_min) and np.all(res <= x_max)
        assert np.linalg.norm(res - 0.5) < 0.2

if __name__ == "__main__":
    import pytest
    pytest.main(sys.argv + [str(pathlib.Path(__file__).parent)])