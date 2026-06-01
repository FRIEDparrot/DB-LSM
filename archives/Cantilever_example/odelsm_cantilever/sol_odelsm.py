import os
from cellgen import ODELSMProblemConfig
from demos.cantilever_beam import CantileverODELSMProblem
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    cfg = ODELSMProblemConfig(
        vol_frac=0.4,
        max_iterations=100,
        initialize_density_at_first=0.1,
        result_dir="cantilever_odelsm_smoke_results",
        save_all_iterations=True,
        save_frequency=1,
        write_csv_log=True,
        store_best_result=True,
        best_result_filename="best_result.npy",
        compute_consist_compliance=True,
    )
    problem = CantileverODELSMProblem(config=cfg)
    problem.solve()


if __name__ == "__main__":
    main()
