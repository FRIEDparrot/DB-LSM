from pathlib import Path
from archives.utils import report_all_compliance_results
from cellgen.cells import StrutCell
from cellgen.cells.data import get_kelvin_data, get_star_cube_data 
from cellgen import SIMPOptimProblemConfig
from demos.cell_conn import CellConnSIMPProblem
from cellgen.utils import Region 

RESULT_DIR = Path(__file__).resolve().parent 

import os 
os.chdir(os.path.dirname(__file__))

def build_cells():
    nodes_octet, grids_octet = get_star_cube_data()
    unit_region = Region([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], dim=3)
    StarCube_Cell = StrutCell(points=nodes_octet, grid=grids_octet, region=unit_region)
    nodes_kelvin, grids_kelvin = get_kelvin_data()
    Kelvin_Cell = StrutCell(points=nodes_kelvin, grid=grids_kelvin, region=unit_region)
    return StarCube_Cell, Kelvin_Cell

def main():
    cfg = SIMPOptimProblemConfig(
        vol_frac=0.10,
    )
    StarCube_Cell, Kelvin_Cell = build_cells()
    problem = CellConnSIMPProblem(
        cell_left=StarCube_Cell,
        cell_right=Kelvin_Cell,
        config=cfg, dim=3, diameter=0.15,
    )
    report_all_compliance_results(result_dir=RESULT_DIR, problem=problem)

if __name__ == "__main__":
    main()
    