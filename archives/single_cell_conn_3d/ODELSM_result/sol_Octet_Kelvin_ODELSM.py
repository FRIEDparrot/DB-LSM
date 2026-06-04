import numpy as np

from cellgen.problems import ODELSMProblemConfig
from cellgen.cells import StrutCell
from cellgen.cells.data import get_octet_truss_data, get_cross_lattice_data, get_kelvin_data, get_star_cube_data
from cellgen.utils import Region

from demos.cell_conn import CellConnODELSMProblem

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
    conn_pair = "StarCube_Kelvin"
    for vol_frac in [0.10]:
        vf_str = f"{vol_frac:.3f}".replace(".", "_")
        print(f"Running optimization with volume fraction: {vf_str}")
        Octet_Cell, Kelvin_Cell = build_cells()
        cfg = ODELSMProblemConfig(
            vol_frac=vol_frac,
            max_iterations=70,
            result_dir=f"{conn_pair}_odelsm_r1.5/results_{conn_pair}/{conn_pair}_vf_{vf_str}",
            sensitivity_filter_radius=1.5,
            store_best_result=True,
        )
        print("Starting optimization...")
        problem = CellConnODELSMProblem(
            cell_left=Octet_Cell,
            cell_right=Kelvin_Cell,
            config=cfg,
            dim=3,
            diameter=0.15,
            nx=80,
            ny=28,
            nz=28,
        )
        print("Optimization problem initialized. Starting solve...")
        problem.solve()
    print("All optimizations completed.")

if __name__ == "__main__":
    main()
    