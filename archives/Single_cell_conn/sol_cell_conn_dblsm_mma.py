from cellgen.drivers import DensityLSMDriverConfig
from cellgen.problems import DensityLSMProblemConfig
from demos.cell_conn.cell_conn_DBLSM import CellConnDBLSMProblem

def main():
    cfg = DensityLSMProblemConfig(
        vol_frac=0.3,
        max_iterations=80,
        backend_type="mma-bridged",
        use_HJ_steps=False,
        beta_init=10,
        beta_second=20,
        beta_max=25,
        penalty=3.0,
        density_reinit_interval=10,
        result_dir="cell_conn_dblsm_mma_small_beta",
        result_filename="cell_conn_dblsm.xdmf",
        history_filename="cell_conn_dblsm_history.csv",
        volume_penalty=1e4,  # increase volume penalty
    )
    drv_cfg = DensityLSMDriverConfig()
    problem = CellConnDBLSMProblem(config=cfg)
    problem.solve(driver_config=drv_cfg)

if __name__ == "__main__":
    main()