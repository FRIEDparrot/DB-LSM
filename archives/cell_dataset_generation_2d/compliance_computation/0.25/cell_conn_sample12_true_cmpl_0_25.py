from dolfinx import io
import numpy as np
from pathlib import Path
from cellgen import SIMPOptimProblemConfig
from cellgen.cells import StrutCell
from cellgen.cells.data import get_triple_contact_web_data_2d, get_rect_pivot_data_2d
from cellgen.utils import Region

from demos.cell_conn import CellConnSIMPProblem
from archives.utils import (
    report_all_compliance_results, 
)

import os 
os.chdir(os.path.dirname(__file__))

def main():
    RESULT_DIR = Path(__file__).resolve().parent
    c1_p, c1_g = get_triple_contact_web_data_2d(t=0.20)
    c2_p, c2_g =  get_rect_pivot_data_2d(t=0.30)
    reg = Region([0.0, 0.0], [1.0, 1.0], dim=2)  
    c1 = StrutCell(region=reg, points=c1_p, grid=c1_g)
    c2 = StrutCell(region=reg, points=c2_p, grid=c2_g) 
    problem = CellConnSIMPProblem(config=SIMPOptimProblemConfig(
        vol_frac=0.25
    ), cell_left=c1, cell_right=c2, dim=2)
    
    report_all_compliance_results(RESULT_DIR, problem)
if __name__ == "__main__":
    main() 