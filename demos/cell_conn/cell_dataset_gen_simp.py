import os
from pathlib import Path

import numpy as np

from cellgen.cells import StrutCellRecord, StrutLatticeDatabase
from cellgen.problems import SIMPOptimProblemConfig
from cellgen.utils import Region
from demos.cell_conn import CellConnSIMPProblem

os.chdir(os.path.dirname(os.path.realpath(__file__)))

database_path = (
    Path(__file__).resolve().parents[2]
    / "archives"
    / "cell_dataset_generation_2d"
    / "database"
    / "lattice_db_2d.pkl"
)
print(f"Loading cell database from {database_path}...")
db = StrutLatticeDatabase.load(database_path)


def sample_random_cell_pair(seed: int | None = None) -> tuple[StrutCellRecord, StrutCellRecord]:
    r"""
    Build a non-default left/right cell pair for dataset generation.
    """
    cell_region = Region([0.0, 0.0], [1.0, 1.0], dim=2)
    cells = db.sample(2, region=cell_region, as_records=True, replace=True, seed=seed)
    cell_left, cell_right = cells
    return cell_left, cell_right


def main() -> None:
    run_seed = 42
    sample_num = 50
    volume_fractions = [0.2, 0.25, 0.3, 0.4, 0.5]

    rng = np.random.default_rng(run_seed)
    sample_seeds = rng.integers(0, 2**31 - 1, size=sample_num, dtype=np.int64)

    for sample_idx, seed in enumerate(sample_seeds, start=1):
        cell1, cell2 = sample_random_cell_pair(seed=int(seed))
        left_cell, right_cell = cell1.to_strut_cell(), cell2.to_strut_cell()
        sample_tag = f"sample_{sample_idx:03d}_{cell1.name}_{cell2.name}"
        print(f"Begin cell connection generation for {cell1.name} and {cell2.name}")

        for volume_frac in volume_fractions:
            cfg = SIMPOptimProblemConfig(
                vol_frac=volume_frac,
                max_iterations=70,
                result_dir=f"./database_simp/{sample_tag}",
                result_filename=f"{sample_tag}_conn_simp_vf{volume_frac}.xdmf",
                history_filename=f"{sample_tag}_conn_simp_history_vf{volume_frac}.csv",
                store_density_results=True,
                density_results_filename=f"{sample_tag}_conn_simp_density_vf{volume_frac}.npy",
                save_result_plot=True,
                result_plot=f"{sample_tag}_conn_simp_vf{volume_frac}.png",
                penalty=3.0,
                filter_radius=3.0,
                backend="oc",
            )
            problem = CellConnSIMPProblem(
                config=cfg,
                cell_left=left_cell,
                cell_right=right_cell,
            )
            problem.solve()

    print("End cell dataset generation")


if __name__ == "__main__":
    main()
