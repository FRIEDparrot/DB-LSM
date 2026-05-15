from cellgen.problems import SIMPOptimProblemConfig
from cellgen.cells import StrutCell
from cellgen.cells.data import get_octet_truss_data, get_kelvin_data
from cellgen.utils import Region

from demos.cell_conn import CellConnSIMPProblem

import os
os.chdir(os.path.dirname(__file__))

def build_cells():
    nodes_octet, grids_octet = get_octet_truss_data()
    unit_region = Region([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], dim=3)
    Octet_Cell = StrutCell(points=nodes_octet, grid=grids_octet, region=unit_region)
    nodes_kelvin, grids_kelvin = get_kelvin_data()
    Kelvin_Cell = StrutCell(points=nodes_kelvin, grid=grids_kelvin, region=unit_region)
    return Octet_Cell, Kelvin_Cell

def main():
    Octet_Cell, Kelvin_Cell = build_cells()
    cfg = SIMPOptimProblemConfig(
        vol_frac=0.2,
        max_iterations=50,
        result_dir="cell_conn_3d_simp_results",
        result_filename="cell_conn_3d_simp.xdmf",
        history_filename="cell_conn_3d_history.csv",
        backend="oc",
    )
    print("Starting optimization...")
    problem = CellConnSIMPProblem(
        cell_left=Octet_Cell,
        cell_right=Kelvin_Cell,
        config=cfg,
        dim=3,
        diameter=0.2
    )
    print("Optimization problem initialized. Starting solve...")
    problem.solve()

if __name__ == "__main__":
    main()