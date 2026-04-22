import os
from demos.mbb_beam.mbb_beam_DBSLM import MBBDensityLSMProblem
from cellgen.problems import DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig
from pyinstrument import Profiler

os.chdir(os.path.dirname(__file__))

def main():
    config = DensityLSMProblemConfig(
        vol_frac=0.4,
        max_iterations=10,
        use_HJ_steps=True,
        backend_type="oc",
        penalty=3.0,
        density_reinit_interval=10,
        force_switch_threshold=0.01, # instantly swtich to lsm
        result_dir="../mbb_beam_examples/DBLSM/density_lsm_results",
        density_filter_radius=1.5,
        density_iteration_prop=0.1,
        heuristic_prop=0.1,
    )
    problem = MBBDensityLSMProblem(
        config=config, L=1.5, H = 0.5,
        elx=120, ely=40, hole_x=3, hole_y=1,
    )
    drv_cfg = DensityLSMDriverConfig()
    print("Begin MBB beam optimization")
    profiler = Profiler()
    profiler.start()
    problem.solve(driver_config=drv_cfg)
    profiler.stop()
    with open("profile_dblsm_lsm.html", "w") as f:
        f.write(profiler.output_html())
    print("End MBB beam optimization")

if __name__ == "__main__":
    main()