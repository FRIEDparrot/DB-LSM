import os
from cellgen import DensityLSMProblemConfig
from demos.plate_support_3d import PlateSupport3DDBLSMProblem

def main():
    os.chdir(os.path.dirname(__file__))
    cfg = DensityLSMProblemConfig(
        vol_frac=0.3,
        max_iterations=2,
        use_HJ_steps=False,
        backend_type="mma-bridged",
        penalty=3.0,
        density_reinit_interval=10,
        beta_init=8.0,
        beta_second=100.0,
        beta_max=100.0,
        result_dir="test_3d_picture",
        result_filename="plate_support_3d_dbslm_result.xdmf",
        history_filename="plate_support_3d_dbslm_history.csv",
        density_filter_radius=1.5,
        norm_factor=3.0,
        mma_auxiliary_penalty=1.0e8,
        save_best_result_plot=True,
        best_result_filename="plate_support_3d_dbslm_best_result.png",
    )
    problem = PlateSupport3DDBLSMProblem(config=cfg)
    problem.solve()


if __name__ == "__main__":
    main()
