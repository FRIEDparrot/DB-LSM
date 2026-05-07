import os

from cellgen.cells import StrutCellRecord, StrutLatticeDatabase
from cellgen.problems import DensityLSMProblemConfig, DensityLSMDriverConfig
from cellgen.utils import Region
from demos.cell_conn.cell_conn_DBLSM import CellConnDBLSMProblem

os.chdir(os.path.dirname(os.path.realpath(__file__)))

database_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "database/lattice_db_2d.pkl")
db = StrutLatticeDatabase.load(database_path)

def build_random_cell_pair() -> tuple[StrutCellRecord, StrutCellRecord]:
    r"""
    Build a non-default left/right cell pair for dataset generation.
    """
    cell_region = Region([0.0, 0.0], [1.0, 1.0], dim=2)
    cells = db.sample(2, region=cell_region, as_records=True, replace=True, seed=42)
    cell_left, cell_right = cells
    return cell_left, cell_right



if __name__ == "__main__":
    cell1, cell2 = build_random_cell_pair()
    left_cell, right_cell = cell1.to_strut_cell(), cell2.to_strut_cell()
    print(f"Begin cell connection generation for {cell1.name} and {cell2.name}")
    cfg = DensityLSMProblemConfig(
        vol_frac=0.3,
        max_iterations=10,
        penalty=3.0,
        density_filter_radius=1.5,
        backend_type="oc",
        volume_penalty=1e5,
        result_dir=f"./database/conn_dblsm_{cell1.name}_{cell2.name}",
    )
    problem = CellConnDBLSMProblem(
        config=cfg, cell_left=left_cell, cell_right=right_cell
    )
    driver_config =  DensityLSMDriverConfig(
        hole_nucleation=False,
    )
    problem.solve(driver_config=driver_config)
    print("End cell dataset generation")
