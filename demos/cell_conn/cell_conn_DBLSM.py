from Cython.Compiler.Errors import hold_errors
from dolfinx import fem
from dolfinx_mpc import LinearProblem as MPCLinearProblem
import ufl

from cellgen.mechanics import strain, stress_e
from cellgen.problems import DensityLSMOptimProblem, DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig
from cellgen.benchmarks.cell_conn_top import initialize_cell_conn_top


class CellConnDBLSMProblem(DensityLSMOptimProblem):
    def __init__(self, config: DensityLSMProblemConfig):
        mat, msh, V0, V1, V2, phi0, rho0, bcs, ds_load, design_mask, mpc, periodic_master, vf = initialize_cell_conn_top()
        if abs(vf - config.vol_frac) > 0.05:
            print("Warning: Initial volume fraction ({:.3f}) differs significantly from reference ({:.3f}). Consider adjusting the volume fraction".format(vf, config.vol_frac))
        super().__init__(
            mat=mat,
            msh=msh,
            V0=V0,
            V1=V1,
            phi0=phi0,
            config=config,
            design_mask=design_mask,
        )

        self.V2 = V2
        self.rho0 = rho0
        self.bcs = bcs
        self.ds_load = ds_load
        self.mpc = mpc
        self.periodic_master = periodic_master

        self.initialize_solver()

    def initialize_solver(self):
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)

        self._mu = fem.Function(self.V0)
        self._lmbda = fem.Function(self.V0)

        eps_u = strain(u)
        sigma_u = stress_e(mu=self._mu, lmbda=self._lmbda, epsilon=eps_u)
        eps_v = strain(v)

        self._a = ufl.inner(sigma_u, eps_v) * ufl.dx

        # Horizontal traction on left boundary (x = -1.55).
        traction = fem.Constant(self.msh, (1e5, 0.0))
        self._L = ufl.inner(traction, v) * self.ds_load
        self._u_sol = fem.Function(self.V2)

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]

        mpc_problem = MPCLinearProblem(
            self._a,
            self._L,
            self.mpc,
            bcs=self.bcs,
            petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        )
        self._u_sol = mpc_problem.solve()
        return self._u_sol


if __name__ == "__main__":
    cfg = DensityLSMProblemConfig(
        vol_frac=0.3,
        max_iterations=100,
        backend_type="mma-bridged",
        use_HJ_steps=True,
        penalty=3.5,
        density_reinit_interval=10,
        result_dir="cell_conn_dblsm_results",
        result_filename="cell_conn_dblsm.xdmf",
        history_filename="cell_conn_dblsm_history.csv",
        volume_penalty=2e5,  # increase volume penalty
    )
    drv_cfg = DensityLSMDriverConfig()
    problem = CellConnDBLSMProblem(config=cfg)
    problem.solve(driver_config=drv_cfg)
