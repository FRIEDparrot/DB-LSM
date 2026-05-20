import os

from dolfinx import fem
import ufl

from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.mechanics import strain, stress_e
from cellgen.problems import ODELSMProblem, ODELSMProblemConfig
from cellgen.utils import solve_linear_problem


class CantileverODELSMProblem(ODELSMProblem):
    def __init__(
            self,
            config: ODELSMProblemConfig,
            elx: int = 150,
            ely: int = 50,
            hole_x: int = 8,
            hole_y: int = 4,
            cond: str = "holes",
    ):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example_mid(
            L=1.5,
            H=0.5,
            elx=elx,
            ely=ely,
            hole_x=hole_x,
            hole_y=hole_y,
            cond=cond,
        )
        V0 = fem.functionspace(msh, ("DG", 0))
        rho0 = fem.Function(V0, name="rho0")   # just set it as 0 all the way 
        super().__init__(
            mat=mat,
            msh=msh,
            V0=V0,
            V1=V1,
            rho0=rho0,
            config=config,
        )
        self.V2 = V2
        self.bcs = bcs
        self.ds_load = ds_load
        self.traction = fem.Constant(msh, (0.0, -1.5e6))

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        eps_u = strain(u)
        eps_v = strain(v)
        sigma_u = stress_e(mu=mu, lmbda=lmbda, epsilon=eps_u)

        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(self.traction, v) * self.ds_load

        u_sol = fem.Function(self.V2)
        solve_linear_problem(a, L, u_sol, bcs=self.bcs)
        return u_sol


def main() -> None:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    cfg = ODELSMProblemConfig(
        vol_frac=0.4,
        max_iterations=100,
        initialize_density_at_first=0.1,
        result_dir="cantilever_odelsm_smoke_results",
        save_all_iterations=True,
        save_frequency=1,
        write_csv_log=True,
    )
    problem = CantileverODELSMProblem(config=cfg)
    problem.solve()


if __name__ == "__main__":
    main()
