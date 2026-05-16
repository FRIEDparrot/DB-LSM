from cellgen import SIMPOptimProblemConfig
from demos.cell_conn import CellConnSIMPProblem
from build_test_cell import diamond_cell, pivot_cell
from build_test_cell import diamond_cell, pivot_cell 
import os
os.chdir(os.path.dirname(os.path.realpath(__file__))) 

def main():
    cfg = SIMPOptimProblemConfig(
        vol_frac=0.3,
        max_iterations=50,
        result_dir="cell_conn_simp_results",
        result_filename="cell_conn_simp.xdmf",
        history_filename="cell_conn_history.csv",
        backend="oc",
    )
    problem = CellConnSIMPProblem(cfg, cell_left=diamond_cell, cell_right=pivot_cell)
    problem.solve()

if __name__ == "__main__":
    main()