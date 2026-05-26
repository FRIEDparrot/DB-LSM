from cellgen.cells import StrutCell
from cellgen.problems import LevelSetProblemConfig
from cellgen.utils import Region

from demos.cell_conn import CellConnLSMProblem
from build_test_cell import diamond_cell, pivot_cell  

def main():
    import os 
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    from cellgen.cells.data import get_center_diamond_data_2d, get_hexagon_star_data_2d
    config = LevelSetProblemConfig(
        vol_frac=0.3,
        volume_penalty=100.0,
        max_iterations=200,
        velocity_factor=0.5,
        result_dir="cell_conn_lsm",
        tol=1e-20,
        save_result_plot=True,
        store_final_result=True,
    )
    problem = CellConnLSMProblem(cell1=diamond_cell, cell2=pivot_cell, config=config)
    problem.solve()
    
if __name__ == "__main__":
    main()
