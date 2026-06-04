import os
import numpy as np

from cellgen.cells import StrutCellRecord, StrutLatticeDatabase
from cellgen.problems import LevelSetProblemConfig
from cellgen.utils import Region
from demos.cell_conn import CellConnLSMProblem

os.chdir(os.path.dirname(os.path.realpath(__file__)))

database_path = "./database/lattice_db_2d.pkl"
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
    sample_num = 70
    rng = np.random.default_rng(run_seed)
    sample_seeds = rng.integers(0, 2**31 - 1, size=sample_num, dtype=np.int64)

    for sample_idx, seed in enumerate(sample_seeds, start=1):
        if sample_idx != 12:
            continue 
        cell1, cell2 = sample_random_cell_pair(seed=int(seed))
        left_cell, right_cell = cell1.to_strut_cell(), cell2.to_strut_cell()
        sample_tag = f"sample_{sample_idx:03d}_{cell1.name}_{cell2.name}"
        print(f"Begin cell connection generation for {cell1.name} and {cell2.name}")

        for volume_frac in [0.2, 0.25, 0.3, 0.4, 0.5, 0.65]:
            cfg = LevelSetProblemConfig(
                vol_frac=volume_frac,
                max_iterations=200,
                result_dir=f"./database_lsm/{sample_tag}",
                result_filename=f"result_{sample_tag}_vf{volume_frac:.2f}.xdmf",
                history_filename=f"history_{sample_tag}_vf{volume_frac:.2f}.csv",
                store_final_result=True,
                final_result_filename=f"final_result_lsm_{sample_tag}_vf{volume_frac:.2f}.npy",
                save_result_plot=True,
                result_plot=f"final_result_lsm_{sample_tag}_vf{volume_frac:.2f}.png",
            )
            problem = CellConnLSMProblem(
                cell1 = left_cell,
                cell2 =right_cell,
                config=cfg,
            )
            problem.solve()

    print("End cell dataset generation")


if __name__ == "__main__":
    main()
