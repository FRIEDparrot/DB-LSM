from gripper_simp import GripperSIMPProblem
from cellgen.problems import SIMPOptimProblemConfig
import os

os.chdir(os.path.dirname(__file__))

def main():
    cfg = SIMPOptimProblemConfig(
        vol_frac=0.40,
        penalty=3.0,
        max_iterations=100,
        backend="mma",
        filter_radius=3.0,
        result_dir="gripper_simp_oc_test",
        result_filename="gripper_simp_result.xdmf",
        history_filename="gripper_simp_history.csv",
    )
    print("making pre-computations, this may take a while...")
    problem = GripperSIMPProblem(cfg)
    print("starting optimization...")
    problem.solve()
    print("finished optimization")

if __name__ == "__main__":
    main()