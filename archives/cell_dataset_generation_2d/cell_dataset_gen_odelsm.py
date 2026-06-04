import os
import numpy as np

from cellgen.cells import StrutCellRecord, StrutLatticeDatabase
from cellgen.problems import ODELSMProblemConfig
from cellgen.utils import Region
from demos.cell_conn import CellConnODELSMProblem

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


def main():
    run_seed = 42
    sample_num = 50
    rng = np.random.default_rng(run_seed)
    sample_seeds = rng.integers(0, 2**31 - 1, size=sample_num, dtype=np.int64)
    for sample_idx, seed in enumerate(sample_seeds, start=1):
        if sample_idx not in [12, 24]:
            continue
        cell1, cell2 = sample_random_cell_pair(seed=int(seed))
        left_cell, right_cell = cell1.to_strut_cell(), cell2.to_strut_cell()
        sample_tag = f"sample_{sample_idx:03d}_{cell1.name}_{cell2.name}"
        print(f"Begin cell connection generation for {cell1.name} and {cell2.name}")

        for volume_frac in [0.2, 0.25, 0.3, 0.4, 0.5, 0.65]:
            cfg = ODELSMProblemConfig(
                vol_frac=volume_frac,
                max_iterations=70,
                penalty=3.0,
                result_dir=f"./database_odelsm/{sample_tag}",
                result_filename=f"{sample_tag}_conn_odelsm_vf{volume_frac}.xdmf",
                history_filename=f"{sample_tag}_conn_odelsm_history_vf{volume_frac}.csv",
                save_best_result_plot=True,
                best_result_plot=f"{sample_tag}_conn_odelsm_vf{volume_frac}.png",
                strict_boundary_mask=False,
                store_best_result=True,
                best_result_filename=f"{sample_tag}_conn_odelsm_vf{volume_frac}.xdmf",
            )
            problem = CellConnODELSMProblem(
                config=cfg, cell_left=left_cell, cell_right=right_cell,
            )
            problem.solve()
    print("End cell dataset generation")

if __name__ == "__main__":
    main()