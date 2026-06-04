from cellgen.problems import LevelSetProblemConfig
from demos.cantilever_beam.cantilever_LevelSet import CantileverBeamLSMProblem
import os
os.chdir(os.path.dirname(__file__))

def solve_optimization():
    # define a material property, create mesh and SDF function
    config = LevelSetProblemConfig(
        vol_frac=0.4,
        max_iterations=50,
        mu_lsm=1.0,
        velocity_factor=0.5,
        volume_penalty=20.0,
        result_dir="level_set_optim_results/",
        apply_allenChain_filter=True,
        apply_sensitivity_filter=True,
        save_levelset_image=True,
        use_hilbertian_extension=True,
        store_final_result=True,
    )
    problem = CantileverBeamLSMProblem(config=config)
    problem.solve()


if __name__ == "__main__":
    solve_optimization()