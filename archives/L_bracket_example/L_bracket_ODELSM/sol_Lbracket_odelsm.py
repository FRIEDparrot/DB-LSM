from cellgen import ODELSMProblemConfig
from demos.L_bracket import Lbracket_ODELSM_Problem
import os
os.chdir(os.path.dirname(__file__))

def main(): 
    cfg = ODELSMProblemConfig(
        vol_frac=0.4,
        max_iterations=50, 
        initialize_density_at_first=0.1,
        result_dir="L_bracket_ODELSM_results",
        store_best_result=True,
        sensitivity_filter_radius=3.0,
    )
    problem = Lbracket_ODELSM_Problem(config=cfg)
    problem.solve()

if __name__ == "__main__": 
    main()