import numpy as np

from cellgen.problems import DensityLSMProblemConfig, DensityLSMDriverConfig
from cellgen.cells import StrutCell
from cellgen.cells.data import get_octet_truss_data, get_kelvin_data
from cellgen.utils import Region

from demos.cell_conn import CellConnDBLSMProblem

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
    for vol_frac in np.arange(0.1, 0.4, 0.05):
        print(f"Running optimization with volume fraction: {vol_frac}")
        Octet_Cell, Kelvin_Cell = build_cells()
        cfg = DensityLSMProblemConfig(
            vol_frac=vol_frac,
            max_iterations=70,
            backend_type="mma-bridged",
            penalty=3.0,
            result_dir=f"results_oc_vol_frac_{vol_frac}",
            result_filename=f"cell_conn_dblsm_vol_frac_{vol_frac}.xdmf",
            history_filename=f"cell_conn_dblsm_history_vol_frac_{vol_frac}.csv",
            mma_auxiliary_penalty=1e8,
            density_filter_radius=1.5,
            norm_factor=3.0,
        )
        print("Starting optimization...")
        problem = CellConnDBLSMProblem(
            cell_left=Octet_Cell,
            cell_right=Kelvin_Cell,
            config=cfg,
            dim=3,
            diameter=0.2
        )
        print("Optimization problem initialized. Starting solve...")
        problem.solve()
    print("All optimizations completed.")

if __name__ == "__main__":
    main()