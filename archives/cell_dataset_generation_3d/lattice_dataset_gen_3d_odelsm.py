import os
from pathlib import Path

import numpy as np

from cellgen.cells import StrutCellRecord, StrutLatticeDatabase
from cellgen.problems import ODELSMProblemConfig
from cellgen.utils import Region
from demos.cell_conn import CellConnODELSMProblem


SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(SCRIPT_DIR)

DATABASE_PATH = SCRIPT_DIR / "database" / "strut_lattice_database_3d.pkl"
print(f"Loading cell database from {DATABASE_PATH}...")
db = StrutLatticeDatabase.load(str(DATABASE_PATH))


def sample_random_cell_pair(seed: int | None = None) -> tuple[StrutCellRecord, StrutCellRecord]:
    r"""
    Build a non-default left/right cell pair for dataset generation.
    """
    cell_region = Region([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], dim=3)
    cells = db.sample(2, region=cell_region, as_records=True, replace=True, seed=seed)
    cell_left, cell_right = cells
    return cell_left, cell_right


def main() -> None:
    run_seed = 42
    sample_num = 20
    rng = np.random.default_rng(run_seed)

    lattice_db = StrutLatticeDatabase.load(str(DATABASE_PATH))
    lattice_db.summary()
    sample_seeds = rng.integers(0, 2**31 - 1, size=sample_num, dtype=np.int64)

    for sample_idx, seed in enumerate(sample_seeds, start=1):
        cell1, cell2 = sample_random_cell_pair(seed=int(seed))
        cell_def_region = Region([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], dim=3)
        left_cell = cell1.to_strut_cell(region=cell_def_region)
        right_cell = cell2.to_strut_cell(region=cell_def_region)
        sample_tag = f"sample_{sample_idx:03d}_{cell1.name}_{cell2.name}"

        print(f"Begin cell connection generation for {cell1.name} and {cell2.name}")
        for vol_frac in [0.1, 0.15]:
            vf_str = f"{vol_frac:.3f}".replace(".", "_")
            conn_pair = f"{sample_tag}_vf_{vol_frac:.2f}"
            cfg = ODELSMProblemConfig(
                vol_frac=vol_frac,
                max_iterations=70,
                penalty=3.0,
                result_dir=f"database_odelsm/results_{sample_tag}/{conn_pair}",
                result_filename=f"cell_conn_odelsm_vol_frac_{vf_str}.xdmf",
                history_filename=f"cell_conn_odelsm_history_vol_frac_{vf_str}.csv",
                save_best_result_plot=True,
                best_result_plot=f"best_result_plot_vf{vf_str}.png",
            )
            print("solving connections :", conn_pair)
            problem = CellConnODELSMProblem(
                config=cfg,
                cell_left=left_cell,
                cell_right=right_cell,
                diameter=0.15,
                dim=3,
                nx=80,
                ny=28,
                nz=28,
            )
            problem.solve()


if __name__ == "__main__":
    main()
