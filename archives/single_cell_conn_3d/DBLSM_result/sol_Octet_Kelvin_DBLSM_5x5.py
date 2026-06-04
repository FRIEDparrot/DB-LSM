import numpy as np

from cellgen.problems import DensityLSMProblemConfig, DensityLSMDriverConfig
from cellgen.cells import StrutCell
from cellgen.cells.data import get_octet_truss_data, get_cross_lattice_data, get_kelvin_data, get_star_cube_data
from cellgen.utils import Region

from demos.cell_conn import CellConnDBLSMProblem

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
    for vol_frac in [0.1, 0.15]:
        vf_str = f"{vol_frac:.3f}".replace(".", "_")
        print(f"Running optimization with volume fraction: {vf_str}")
        Octet_Cell, Kelvin_Cell = build_cells()

        meta = "with_HJ_steps_5x5holes_r004"
        cfg = DensityLSMProblemConfig(
            vol_frac=vol_frac,
            max_iterations=70,
            backend_type="mma-bridged",
            use_HJ_steps=True,
            penalty=3.0,
            result_dir=f"{conn_pair}_dblsm_{meta}/results_vf_{vf_str}",
            result_filename=f"cell_conn_dblsm_vol_frac_{vf_str}.xdmf",
            history_filename=f"cell_conn_dblsm_history_vol_frac_{vf_str}.csv",
            mma_auxiliary_penalty=1e8,
            density_filter_radius=1.5,
            norm_factor=3.0,
            volume_penalty=1e3,  # increase volume penalty in H-J update steps
            strict_boundary_mask=False,
            store_best_result=True,
        )
        print("Starting optimization...")
        problem = CellConnDBLSMProblem(
            cell_left=Octet_Cell,
            cell_right=Kelvin_Cell,
            config=cfg,
            dim=3,
            diameter=0.15,
            nx=80,
            ny=28,
            nz=28,
            center_holes=(5, 5, 5),
            center_hole_radius= 0.04,
            center_void_factors=2.0
        )
        print("Optimization problem initialized. Starting solve...")
        problem.solve()
    print("All optimizations completed.")

if __name__ == "__main__":
    main()