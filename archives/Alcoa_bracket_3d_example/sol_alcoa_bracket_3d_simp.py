from cellgen import SIMPOptimProblemConfig 
from demos.alcoa_aerocraft_bracket import AlcoaBracketSIMPProblem
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def main():
    for vol_frac in [0.15, 0.2, 0.25]:
        vf_str = str(int(vol_frac * 100)).zfill(2)
        config = SIMPOptimProblemConfig(
            vol_frac=vol_frac,
            max_iterations=70, 
            result_dir='alcoa_bracket_3d_simp_vf_{}'.format(vf_str),
            penalty=3.0,
        )
        print('Running Alcoa Bracket 3D SIMP optimization:')
        problem = AlcoaBracketSIMPProblem(config=config)
        problem.solve()

if __name__ == '__main__':
    main()