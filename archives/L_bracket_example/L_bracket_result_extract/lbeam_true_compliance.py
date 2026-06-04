from pathlib import Path

from cellgen import SIMPOptimProblemConfig
from demos.L_bracket import LBEAMSIMPProblem
from archives.utils import (
    report_all_compliance_results,
)

RESULT_DIR = Path(__file__).resolve().parent

def main() -> None:
    problem = LBEAMSIMPProblem(SIMPOptimProblemConfig(vol_frac=0.4))
    report_all_compliance_results(RESULT_DIR, problem)

if __name__ == "__main__":
    main()
