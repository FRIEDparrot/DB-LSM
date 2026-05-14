from demos.gripper import GripperSIMPProblem
from cellgen.problems import SIMPOptimProblemConfig
import os

os.chdir(os.path.dirname(__file__))

def main():
    cfg = SIMPOptimProblemConfig(
        vol_frac=0.25,
        penalty=3.5,
        max_iterations=200,
        backend="oc",
        mma_auxiliary_penalty=1e8,
        mma_move=0.2,
        filter_radius=1.5,
        result_dir="gripper_simp_compliance",
        result_filename="gripper_simp_result.xdmf",
        history_filename="gripper_simp_history.csv",
        use_proj_filter=False,
    )
    print("making pre-computations, this may take a while...")
    # use the compliance as the target
    problem = GripperSIMPProblem(cfg, use_compliance_target=True)
    print("starting optimization...")
    problem.solve()
    print("finished optimization")

if __name__ == "__main__":
    main()