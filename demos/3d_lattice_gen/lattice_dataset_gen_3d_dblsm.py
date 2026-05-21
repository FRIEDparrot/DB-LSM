import os 
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from cellgen import DensityLSMDriverConfig, DensityLSMOptimProblem, DensityLSMProblemConfig, Region
from cellgen.cells import StrutLatticeDatabase, StrutCellRecord

database_path = "./database/strut_lattice_database_3d.pkl"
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
        left_cell, right_cell = cell1.to_strut_cell(), cell2.to_strut_cell()
        sample_tag = f"sample_{sample_idx:03d}_{cell1.name}_{cell2.name}"
        print(f"Begin cell connection generation for {cell1.name} and {cell2.name}")
        for volume_frac in [0.2, 0.25, 0.3, 0.4, 0.5]:
            cfg = DensityLSMProblemConfig(
                volume_fraction=volume_frac,
                max_iterations=50,
                result_dir=f"lattice_dataset_3d/{sample_tag}/volfrac_{volume_frac:.2f}",
                
            )
            
            # problem = CellConnSIMPProblem(
            #     config=cfg,
            #     cell_left=left_cell,
            #     cell_right=right_cell,
            # )
            # problem.solve()
    # print("Dataset generation complete. Lattices saved in 'lattice_dataset_3d' directory.")


if __name__ == "__main__": 
    main()