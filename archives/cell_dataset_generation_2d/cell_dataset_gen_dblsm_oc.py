import os
import numpy as np

from cellgen.cells import StrutCellRecord, StrutLatticeDatabase
from cellgen.problems import (
    DensityLSMProblemConfig, DensityLSMDriverConfig,
)
from cellgen.utils import Region
from demos.cell_conn import CellConnDBLSMProblem

os.chdir(os.path.dirname(__file__))  # change working directory to the script's directory 

database_path = os.path.join(os.path.dirname(__file__), "database/lattice_db_2d.pkl")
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


def main():
    run_seed = 42
    sample_num = 50
    rng = np.random.default_rng(run_seed)
    sample_seeds = rng.integers(0, 2**31 - 1, size=sample_num, dtype=np.int64)
    for sample_idx, seed in enumerate(sample_seeds, start=1):
        if sample_idx != 12:
            continue 
        cell1, cell2 = sample_random_cell_pair(seed=int(seed))
        definition_region = Region([0.0, 0.0], [1.0, 1.0], dim=2)
        left_cell, right_cell = (
            cell1.to_strut_cell(region=definition_region), 
            cell2.to_strut_cell(region=definition_region),
        )
        
        sample_tag = f"sample_{sample_idx:03d}_{cell1.name}_{cell2.name}"
        print(f"Begin cell connection generation for {cell1.name} and {cell2.name}")
        
        for volume_frac in [0.2, 0.25, 0.3, 0.4, 0.5, 0.65]:
            cfg = DensityLSMProblemConfig(
                vol_frac=volume_frac,
                max_iterations=70,
                penalty=3.0,
                density_filter_radius=1.5,
                backend_type="oc",
                volume_penalty=1e5,
                velocity_factor=0.6,  # for more stable refinement at the later stage
                result_dir=f"./database_dblsm_oc_r1.5/{sample_tag}",
                result_filename=f"{sample_tag}_conn_dblsm_vf{volume_frac}.xdmf",
                history_filename=f"{sample_tag}_conn_dblsm_history_vf{volume_frac}.csv",
                store_best_result=True,
                best_result_filename=f"{sample_tag}_conn_dblsm_best_vf{volume_frac}.npy",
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

if __name__ == "__main__":    
    main()