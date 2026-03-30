import numpy as np 

from cellgen.optim import MMASolver, MMAConfig


def J(x):
    C1 = 0.0624
    return (x[0] + x[1] + x[2] + x[3] + x[4]) * C1

def dJ_dx(x):
    C1 = 0.0624
    return np.array([C1, C1, C1, C1, C1])

def constraint1(x: np.ndarray) -> float:
    return 61 / (x[0] ** 3) + 37 / (x[1] ** 3) + 19 / (x[2] ** 3) + 7 / (x[3] ** 3) + 1 / (x[4] ** 3)  - 1.0

def dc1_dx(x: np.ndarray) -> np.ndarray:
    return np.array([
        -3 * 61 / (x[0] ** 4),
        -3 * 37 / (x[1] ** 4),
        -3 * 19 / (x[2] ** 4),
        -3 * 7  / (x[3] ** 4),
        -3 * 1  / (x[4] ** 4),
    ])

def test_mma_example():
    """
    MMA example in the essay 
    """
    problem = MMASolver(
        low_bnd=np.array([0, 0, 0, 0, 0]) + 1e-5,
        up_bnd=np.array([10, 10, 10, 10, 10]),
        config=MMAConfig(
            dual_max_iter=100,
            dual_step=0.2,
        )
    )
    problem.add_constraint(constraint1, df_dx=dc1_dx,target=0.0)

    x_optim = np.ones(5) * 5.0

    last_J = None
    for i in range(100):
        obj = J(x_optim)
        obj_drv = dJ_dx(x_optim)
        x_optim = problem.step(x0 = x_optim, f0=obj, df0_dx=obj_drv)
        if last_J is not None and abs(obj - last_J) < 1e-5:
            print(f"Converged after {i} iterations.")
            break
        last_J = obj

        print(f"Iteration {i}: x = {x_optim}, J = {obj}, constraint = {constraint1(x_optim)}")

    print("Optimal design variables:", x_optim)
    print("Optimal objective value:", J(x_optim))
    
if __name__ == "__main__":
    test_mma_example()