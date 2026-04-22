from dolfinx import fem
import ufl

from cellgen.benchmarks import initialize_mbb_beam_example
from cellgen.problems import DensityLSMOptimProblem
from cellgen.mechanics import strain, stress_e
from cellgen.problems import DensityLSMProblemConfig
from cellgen.utils import solve_linear_problem

class MBBDensityLSMProblem(DensityLSMOptimProblem):
    def __init__(self,
                 config: DensityLSMProblemConfig,
                 L=1.5,
                 H=0.5,
                 elx=120,
                 ely=40,
                 hole_x=6,
                 hole_y=2):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_mbb_beam_example(
            hole_x=hole_x, hole_y=hole_y, elx=elx, ely=ely, L=L, H=H, radius=0.075, void_factors=(4.0, 4.0)
        )
        V0 = fem.functionspace(msh, ("DG", 0))
        super(MBBDensityLSMProblem, self).__init__(mat=mat, msh=msh, V0=V0, V1=V1, phi0=phi0, config=config)
        self.pressure = fem.Constant(msh, (0.0, -1e6))  # downward surface load
        self.V2 = V2
        self.bcs = bcs
        self.ds_load = ds_load

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        """
        NOTE : Use "solve_linear_problem" instead of "LinearProblem" to solve the linear system,
            cuz it should use preonly + cg

        .. code::

        :param mu:
        :param lmbda:
        :return:
        """
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        eps_u = strain(u)
        sigma_u = stress_e(mu=mu, lmbda=lmbda, epsilon=eps_u)
        eps_v = strain(v)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(self.pressure, v) * self.ds_load
        # problem = LinearProblem(a, L, petsc_options_prefix="fem", bcs=self.bcs)

        u_sol = fem.Function(self.V2)
        solve_linear_problem(a, L, u_sol, bcs=self.bcs)
        return u_sol