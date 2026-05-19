from dolfinx import fem
import ufl

from cellgen import LinearSolver
from cellgen.benchmarks import initialize_mbb_beam_example
from cellgen.mechanics import strain, effective_stress_u
from cellgen.problems import LevelSetOptimProblem, LevelSetProblemConfig
from cellgen.utils import heaviside


class MBBBeamLSMProblem(LevelSetOptimProblem):
    def __init__(self,
                 config: LevelSetProblemConfig,
                 L=1.5,
                 H=0.5,
                 elx=120,
                 ely=40,
                 hole_x=6,
                 hole_y=2,
                 radius=0.05,
                 void_factors=(3.0, 2.0)):
        mat, msh, V1, V2, phi0, bcs, ds_load, velocity_bcs = initialize_mbb_beam_example(
            L=L,
            H=H,
            elx=elx,
            ely=ely,
            hole_x=hole_x,
            hole_y=hole_y,
            radius=radius,
            void_factors=void_factors,
            return_velocity_bcs=True,
        )
        super().__init__(
            mat=mat,
            msh=msh,
            V1=V1,
            phi0=phi0,
            velocity_bcs=velocity_bcs,
            config=config,
        )
        self.V2 = V2
        self.ds_load = ds_load
        self.pressure = fem.Constant(self.msh, (0.0, -1e6))

        u, v = ufl.TrialFunction(self.V2), ufl.TestFunction(self.V2)
        self.phi_input = fem.Function(V1, name="phi_input")
        rho = heaviside(self.phi_input)
        sigma_u = effective_stress_u(mu=self.mat.mu, lmbda=self.mat.lmbda, u=u, rho=rho)
        eps_v = strain(v)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L_form = ufl.inner(self.pressure, v) * self.ds_load
        self._u_sol = fem.Function(self.V2)
        self._solver = LinearSolver(comm=self.msh.comm, a=a, bcs=bcs)
        self._L_form = fem.form(L_form)

    def compute_displacement(self, phi: fem.Function) -> fem.Function:
        self.phi_input.x.array[:] = phi.x.array
        self.phi_input.x.scatter_forward()
        self._solver.solve(L_form=self._L_form, u=self._u_sol)
        return self._u_sol
