import os 
os.chdir(os.path.dirname(__file__)) 

from cellgen import ODELSMProblemConfig
from demos.cantilever_3d import Cantilever3D_ODELSM_Problem

def main():
    config = ODELSMProblemConfig(
        vol_frac=0.25,
        penalty=3.0,
        max_iterations=70,
    )
    problem = Cantilever3D_ODELSM_Problem(config)
    problem.solve()

if __name__ == "__main__":
    main()