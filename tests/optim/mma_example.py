import numpy as np 

from cellgen.optim import MMAProblem, MMAConfig

class TestMMAProblem(MMAProblem):
    def __init__(self, x_min, x_max):
        cfg = MMAConfig(show_convergence_plot=True)
        super().__init__(x_min, x_max, config=cfg)
        
    def objective_function(self, x: np.ndarray) -> float:
        r"""
        Objective function for the MMA example in the essay
        """
        C1 = 0.0624
        return (x[0] +  x[1] + x[2] + x[3] + x[4]) * C1

    def objective_function_derivative(self, x: np.ndarray):
        C1 = 0.0624
        return np.array([C1, C1, C1, C1, C1])

def constraint1(x: np.ndarray) -> float:
    return 61 / (x[0] ** 3) + 37 / (x[1] ** 3) + 19 / (x[2] ** 3) + 7 / (x[3] ** 3) + 1 / (x[4] ** 3) 
    
def test_mma_example():
    """
    MMA example in the essay 
    """
    problem = TestMMAProblem(
        x_min=np.array([0, 0, 0, 0, 0]) + 1e-5, 
        x_max=np.array([10, 10, 10, 10, 10]),    
    )
    problem.add_constraint(constraint1, 1.0)
    x_optim = problem.solve(x0 = np.ones(5) * 5.0, max_iter=100, tol=1e-5)
    print("Optimal design variables:", x_optim)
    print("Optimal objective value:", problem.objective_function(x_optim))
    
if __name__ == "__main__":
    test_mma_example()