from cellgen.problems import LevelSetConfig
from demos.cantilever_beam.cantilever_LevelSet import CantileverBeamProblem
import os
os.chdir(os.path.dirname(__file__))

def solve_optimization():
    # define a material property, create mesh and SDF function
    config = LevelSetConfig(
        vol_frac=0.4,
        max_iterations=50,
        mu_lsm=0.1,
        velocity_factor=1.0,
        result_dir="level_set_optim_results/",
        apply_allenChain_filter=True,
        apply_sensitivity_filter=True,
        apply_helmholtz_filter=False,
        save_levelset_image=True,
        use_hilbertian_extension=True,
    )
    problem = CantileverBeamProblem(config=config)
    problem.solve()


if __name__ == "__main__":
    solve_optimization()