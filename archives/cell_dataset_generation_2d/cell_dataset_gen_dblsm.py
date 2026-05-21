import os
import numpy as np

from cellgen.cells import StrutCellRecord, StrutLatticeDatabase
from cellgen.problems import (
    DensityLSMProblemConfig, DensityLSMDriverConfig,
    SIMPOptimProblem, SIMPOptimProblemConfig
)
from cellgen.utils import Region
from demos.cell_conn import CellConnDBLSMProblem, CellConnSIMPProblem

os.chdir(os.path.dirname(os.path.realpath(__file__)))

database_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "database/lattice_db_2d.pkl")
db = StrutLatticeDatabase.load(database_path)


def sample_random_cell_pair(seed: int | None = None) -> tuple[StrutCellRecord, StrutCellRecord]:
    r"""
    Build a non-default left/right cell pair for dataset generation.
    """
    cell_region = Region([0.0, 0.0], [1.0, 1.0], dim=2)
    cells = db.sample(2, region=cell_region, as_records=True, replace=True, seed=seed)
    cell_left, cell_right = cells
    return cell_left, cell_right


if __name__ == "__main__":
    run_seed = 42
    sample_num = 50
    rng = np.random.default_rng(run_seed)
    sample_seeds = rng.integers(0, 2**31 - 1, size=sample_num, dtype=np.int64)
    for sample_idx, seed in enumerate(sample_seeds, start=1):
        cell1, cell2 = sample_random_cell_pair(seed=int(seed))
        left_cell, right_cell = cell1.to_strut_cell(), cell2.to_strut_cell()
        sample_tag = f"sample_{sample_idx:03d}_{cell1.name}_{cell2.name}"
        print(f"Begin cell connection generation for {cell1.name} and {cell2.name}")
        # generate a sample by SIMP with volume fraction 0.3
        cfg_simp = SIMPOptimProblemConfig(
            vol_frac=0.3,
            max_iterations=50,
            result_dir=f"./database/{sample_tag}",
            result_filename=f"{sample_tag}_conn_simp_vf0.3.xdmf",
            history_filename=f"{sample_tag}_conn_simp_history_vf0.3.csv",
            store_density_results=True,
            density_results_filename=f"{sample_tag}_conn_simp_density_vf0.3.npy",
            penalty=3.0,
            filter_radius=3.0,
            backend="oc",
            save_result_plot=True,
            result_plot=f"{sample_tag}_conn_simp_density_vf0.3.png",
        )
        problem_simp = CellConnSIMPProblem(config=cfg_simp, cell_left=left_cell, cell_right=right_cell)
        problem_simp.solve()

        for volume_frac in [0.2, 0.25, 0.3, 0.4, 0.5, 0.65]:
            cfg = DensityLSMProblemConfig(
                vol_frac=volume_frac,
                max_iterations=70,
                penalty=3.0,
                density_filter_radius=1.5,
                backend_type="mma",
                volume_penalty=1e5,
                velocity_factor=0.6,  # for more stable refinement at the later stage
                result_dir=f"./database/{sample_tag}",
                result_filename=f"{sample_tag}_conn_dblsm_vf{volume_frac}.xdmf",
                history_filename=f"{sample_tag}_conn_dblsm_history_vf{volume_frac}.csv",
                store_best_result=True,
                best_result_filename=f"{sample_tag}_conn_dblsm_best_vf{volume_frac}.xdmf",
                save_best_result_plot=True,
                best_result_plot=f"{sample_tag}_conn_dblsm_best_vf{volume_frac}.png",
            )
            problem = CellConnDBLSMProblem(
                config=cfg, cell_left=left_cell, cell_right=right_cell,
            )
            driver_config = DensityLSMDriverConfig(
                hole_nucleation=False,
            )
            problem.solve(driver_config=driver_config)
    print("End cell dataset generation")
