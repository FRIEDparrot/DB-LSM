import os

from cellgen import ODELSMProblemConfig
from demos.alcoa_aerocraft_bracket import AlcoaBeamODELSMProblem


os.chdir(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    vol_frac = 0.20
    vf_str = str(int(vol_frac * 100))
    cfg = ODELSMProblemConfig(
        vol_frac=vol_frac,
        penalty=3.0,
        max_iterations=100,
        initialize_density_at_first=0.1,
        result_dir=f"alcoa_bracket_3d_odelsm_vf_{vf_str}",
        sensitivity_filter_radius=1.5,
        regularization_factor=0.1,
        regularization_interval=4,
        write_csv_log=True,
        save_best_result_plot=True,
        store_best_result=True,
        best_result_filename="alcoa_bracket_3d_odelsm_best_result.npy",
        rho_min=1e-8,
    )
    problem = AlcoaBeamODELSMProblem(config=cfg)
    problem.solve()


if __name__ == "__main__":
    main()
