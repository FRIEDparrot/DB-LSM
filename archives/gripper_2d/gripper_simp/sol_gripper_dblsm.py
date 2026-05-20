import os 
from cellgen import DensityLSMProblemConfig
from demos.gripper import GripperDBLSMProblem


def main() -> None:
    os.chdir(os.path.dirname(__file__))
    cfg = DensityLSMProblemConfig(
        vol_frac=0.25,
        max_iterations=150,
        backend_type="mma",
        use_HJ_steps=False,
        result_dir="gripper_dbslm_mma_compliance",
        result_filename="gripper_dbslm_mma.xdmf",
        history_filename="gripper_dbslm_mma_history.csv",
        mma_auxiliary_penalty=1.0e8,
        penalty=3.0,
        norm_factor=3.0,
        mma_log_constraint=False,
        apply_proj_filter=False,
        apply_allen_chain_filter=False,
        volume_penalty=1e8,
    )
    problem = GripperDBLSMProblem(cfg, use_compliance_target=True)
    problem.solve()


if __name__ == "__main__":
    main()
