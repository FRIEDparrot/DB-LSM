from cellgen.problems import SIMPOptimProblemConfig
from cellgen.cells import StrutCell
from cellgen.cells.data import get_star_cube_data, get_kelvin_data
from cellgen.utils import Region

from demos.cell_conn import CellConnSIMPProblem

import os
os.chdir(os.path.dirname(__file__))

def build_cells():
    nodes_octet, grids_octet = get_star_cube_data()
    unit_region = Region([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], dim=3)
    Octet_Cell = StrutCell(points=nodes_octet, grid=grids_octet, region=unit_region)
    nodes_kelvin, grids_kelvin = get_kelvin_data()
    Kelvin_Cell = StrutCell(points=nodes_kelvin, grid=grids_kelvin, region=unit_region)
    return Octet_Cell, Kelvin_Cell

def main():
    for vf in [0.1, 0.15]:
        Octet_Cell, Kelvin_Cell = build_cells()
        vf_str = f"{vf:.2f}".replace(".", "_")
        cfg = SIMPOptimProblemConfig(
            vol_frac=vf,
            filter_radius=1.5,
            max_iterations=70,
            result_dir="cell_conn_3d_simp_results_r1.5",
            result_filename=f"cell_conn_3d_simp_vf_{vf_str}_.xdmf",
            history_filename=f"cell_conn_3d_history_vf_{vf_str}.csv",
            backend="oc",
            store_density_results=True,
            density_results_filename=f"cell_conn_3d_density_vf_{vf_str}_.npy",
        )
        print("Starting optimization...")
        problem = CellConnSIMPProblem(
            cell_left=Octet_Cell,
            cell_right=Kelvin_Cell,
            config=cfg,
            dim=3,
            diameter=0.15,
        )
        print("Optimization problem initialized. Starting solve...")
        problem.solve()

if __name__ == "__main__":
    main()