from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem

from cellgen import SIMPOptimProblemConfig
from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.mechanics import effective_lame_params, strain, strain_energy, stress_e
from cellgen.utils import heaviside, solve_linear_problem

from archives.utils import (
    report_all_compliance_results
)
from demos.cantilever_beam import CantileverSIMPProblem

RESULT_DIR = Path(__file__).resolve().parent

p = CantileverSIMPProblem(
    config=SIMPOptimProblemConfig(
        vol_frac=0.4,
    )
)

def main() -> None:
    report_all_compliance_results(result_dir=RESULT_DIR, problem=p)    
if __name__ == "__main__":
    main()
