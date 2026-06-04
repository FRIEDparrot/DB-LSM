from pathlib import Path
from cellgen import SIMPOptimProblemConfig 
from demos.alcoa_aerocraft_bracket import AlcoaBracketSIMPProblem
from archives.utils import report_all_compliance_results

RESULT_DIR = Path(__file__).resolve().parent 



def main() -> None:
    cfg = SIMPOptimProblemConfig(
        vol_frac=0.2,
    )
    problem = AlcoaBracketSIMPProblem(cfg) 
    report_all_compliance_results(RESULT_DIR, problem, rho_min=1e-8)

if __name__ == "__main__":
    main()
