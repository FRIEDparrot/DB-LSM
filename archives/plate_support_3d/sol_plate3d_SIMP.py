import os
from cellgen import SIMPOptimProblemConfig
from demos.plate_support_3d import PlateSupport3DSIMPProblem

def main():
    os.chdir(os.path.dirname(__file__))
    cfg = SIMPOptimProblemConfig(
        vol_frac=0.3,
        max_iterations=80,
        penalty=3.0,
        backend="oc",
        filter_radius=1.5,
        result_dir="plate_support_3d_simp_80",
        result_filename="plate_support_3d_simp_result.xdmf",
        history_filename="plate_support_3d_simp_history.csv",
    )
    problem = PlateSupport3DSIMPProblem(config=cfg)
    print("begin solving problem")
    problem.solve()


if __name__ == "__main__":
    main()
