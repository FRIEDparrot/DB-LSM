from cellgen.drivers import DensityLSMDriverConfig
from cellgen.problems import DensityLSMProblemConfig
from demos.cell_conn.cell_conn_DBLSM import CellConnDBLSMProblem
import os
os.chdir(os.path.dirname(os.path.realpath(__file__)))

def main():
    cfg = DensityLSMProblemConfig(
        vol_frac=0.3,
        max_iterations=80,
        backend_type="oc",
        use_HJ_steps=True,
        penalty=3.0,
        density_reinit_interval=10,
        result_dir="cell_conn_dblsm_oc",
        result_filename="cell_conn_dblsm.xdmf",
        history_filename="cell_conn_dblsm_history.csv",
        volume_penalty=1e4,  # increase volume penalty
    )
    drv_cfg = DensityLSMDriverConfig()
    problem = CellConnDBLSMProblem(config=cfg)
    problem.solve(driver_config=drv_cfg)

if __name__ == "__main__":
    main()