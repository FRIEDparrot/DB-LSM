from dolfinx import  mesh, fem
import ufl
from dolfinx.fem import bcs
from dolfinx.fem.petsc import LinearProblem

from cellgen.benchmarks import initialize_mbb_beam_example
from cellgen.problems import SIMPOptimProblem, SIMPOptimProblemConfig
from cellgen.mechanics import stress_e, strain
from cellgen.utils.fast_linear_solver import solve_linear_problem


class MBBSIMPProblem(SIMPOptimProblem):
    def __init__(self,
                 config: SIMPOptimProblemConfig,
                 L=1.5,
                 H=0.5,
                 elx=120,
                 ely=40,
                 hole_x=6,
                 hole_y=2):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_mbb_beam_example(
            hole_x=hole_x, hole_y=hole_y, elx=elx, ely=ely, L=L, H=H, 
        )
        V0 = fem.functionspace(msh, ("DG", 0))
        super(MBBSIMPProblem, self).__init__(mat=mat, msh=msh, V0=V0, config=config)
        self.pressure = fem.Constant(msh, (0.0, -1e6))  # downward surface load
        self.V2 = V2
        self.bcs = bcs
        self.ds_load = ds_load

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        eps_u = strain(u)
        sigma_u = stress_e(mu=mu, lmbda=lmbda, epsilon=eps_u)
        eps_v = strain(v)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(self.pressure, v) * self.ds_load
        problem = LinearProblem(a, L, bcs=self.bcs, petsc_options_prefix="fem", petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
        u_sol = problem.solve()
        return u_sol

if __name__ == "__main__":
    import os
    os.chdir(os.path.dirname(__file__))
    config = SIMPOptimProblemConfig(
        vol_frac=0.4,
        max_iterations=50,
        result_filename="mbb_beam_result.xdmf",
    )
    beam_problem = MBBSIMPProblem(config=config)
    beam_problem.solve()
