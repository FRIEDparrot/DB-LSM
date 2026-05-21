import os 
import numpy as np

from cellgen import DensityLSMDriverConfig, DensityLSMOptimProblem, DensityLSMProblemConfig, Region
from cellgen.cells import StrutLatticeDatabase, StrutCellRecord
from demos.cell_conn import CellConnDBLSMProblem

os.chdir(os.path.dirname(os.path.abspath(__file__))) 

database_path = "./strut_lattice_database_3d.pkl"
print(f"Loading cell database from {database_path}...")
db = StrutLatticeDatabase.load(database_path)

def sample_random_cell_pair(seed: int | None = None) -> tuple[StrutCellRecord, StrutCellRecord]:
    r"""
    Build a non-default left/right cell pair for dataset generation.
    """
    cell_region = Region([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], dim=3)
    cells = db.sample(2, region=cell_region, as_records=True, replace=True, seed=seed)
    cell_left, cell_right = cells
    return cell_left, cell_right


def main():
    # Create a lattice database
    run_seed = 42
    sample_num = 20
    rng = np.random.default_rng(run_seed)
    lattice_db = StrutLatticeDatabase.load(
        "strut_lattice_database_3d.pkl",
    )
    lattice_db.summary()
    sample_seeds = rng.integers(0, 2**31 - 1, size=sample_num, dtype=np.int64)
    # Generate a dataset of 3D lattices
    for sample_idx, seed in enumerate(sample_seeds, start=1):
        cell1, cell2 = sample_random_cell_pair(seed=int(seed))
        cell_def_region = Region([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], dim=3)
        left_cell, right_cell = cell1.to_strut_cell(region=cell_def_region), cell2.to_strut_cell(region=cell_def_region)
        sample_tag = f"sample_{sample_idx:03d}_{cell1.name}_{cell2.name}"
        print(f"Begin cell connection generation for {cell1.name} and {cell2.name}")
        for vol_frac in [0.1, 0.15, 0.2]:
            conn_pair = f"{sample_tag}_vf_{vol_frac:.2f}"
            vf_str = f"{vol_frac:.2f}".replace(".", "_")
            cfg = DensityLSMProblemConfig(
                vol_frac=vol_frac,
                max_iterations=50,
                backend_type="mma-bridged",
                use_HJ_steps=True,
                penalty=3.0,
                result_dir=f"{conn_pair}/results_vf_{vf_str}P_rev",
                result_filename=f"cell_conn_dblsm_vol_frac_{vf_str}.xdmf",
                history_filename=f"cell_conn_dblsm_history_vol_frac_{vf_str}.csv",
                mma_auxiliary_penalty=1e8,
                density_filter_radius=1.5,
                norm_factor=5.0,
                volume_penalty=1e3,  # increase volume penalty in H-J update steps
                strict_boundary_mask=True,
                store_best_result=True,
                best_result_filename=f"best_result_vf{vf_str}.xdmf",
                best_result_plot=True,
                save_best_result_plot=f"best_result_plot_vf{vf_str}.png",
            )
            print("solving connections : ", conn_pair) 
            problem = CellConnDBLSMProblem(
                config=cfg,
                cell_left=left_cell,
                cell_right=right_cell,
                diameter=0.15,   # slightly increase the diameter to ensure connectivity  
                dim=3,
            )
            driver_cfg = DensityLSMDriverConfig()
            problem.solve(driver_config=driver_cfg)
    # print("Dataset generation complete. Lattices saved in 'lattice_dataset_3d' directory.")


if __name__ == "__main__": 
    main()