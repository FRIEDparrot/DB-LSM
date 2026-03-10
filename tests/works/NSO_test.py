import numpy as np
from nullspace_optimizer import (
    EuclideanOptimizable,
    symbolic_optimizable,
    nlspace_solve,
)
import nullspace_optimizer.examples.basic_examples.utils.draw as draw


# @symbolic_optimizable
class SimpleProblem(EuclideanOptimizable):
    """
    If we don't want to provide dJ and dH, use `@symbolic_optimizable` for compute it automatically

    :param EuclideanOptimizable:
    :return:
    """
    def __init__(self):
        super().__init__()

    def x0(self):
        return np.array([1.0, 1.0])

    def J(self, x):
        return (x[0]+1)**2 + (x[1]+1)**2

    def H(self, x):
        return [
            x[0]**2 + x[1]**2 - 1,
            x[0] + x[1] - 1,
            -x[1] - 0.7
        ]
    # Row vector with the gradient of J
    def dJ(self, x):
        return [2*(x[0]+1), 2*(x[1]+1)]

    # Jacobian matrix of H
    def dH(self, x):
        return [[2*x[0], 2*x[1]],
                [1, 1],
                [0, -1]]
    
def main():
    problem = SimpleProblem()
    opt_results = nlspace_solve(problem, params={ "dt": 0.1 })
    
    draw.drawProblem(SimpleProblem(), [-1.5, 1.5], [-1.5, 1.5])
    draw.drawData(opt_results, f'x0', f'C0', x0=True, xfinal=True, initlabel=None)
    draw.show()

if __name__ == "__main__":
    main()