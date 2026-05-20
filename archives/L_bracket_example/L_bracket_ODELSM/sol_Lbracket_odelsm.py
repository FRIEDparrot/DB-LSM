from cellgen import ODELSMProblemConfig
from demos.L_bracket import Lbracket_ODELSM_Problem
import os
os.chdir(os.path.dirname(__file__))

def main(): 
    cfg = ODELSMProblemConfig(
        vol_frac=0.4,
        max_iterations=100, 
        initialize_density_at_first=0.1,
        result_dir="L_bracket_ODELSM_results",
    )
    problem = Lbracket_ODELSM_Problem(config=cfg)
    problem.solve()

if __name__ == "__main__": 
    main()