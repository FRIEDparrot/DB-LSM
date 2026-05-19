from dolfinx import fem
import ufl

from cellgen import LinearSolver
from cellgen.problems import LevelSetOptimProblem, LevelSetProblemConfig
from cellgen.benchmarks import initialize_L_bracket, initialize_cantilever_example_mid
from cellgen.mechanics import strain, effective_stress_u
from cellgen.utils import heaviside

class LBEAMLSMProblem(LevelSetOptimProblem):
    def __init__(self,
                 config: LevelSetProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_load, design_mask,  velocity_bcs = initialize_L_bracket(return_velocity_bcs=True)
        config.strict_boundary_mask = False
        super().__init__(
            mat=mat, msh=msh, V1=V1, phi0=phi0, velocity_bcs=velocity_bcs, config=config, design_mask=design_mask
        )
        self.V2 = V2
        self.ds_load = ds_load
        # initialize solver, pre-compile the u and v 
        u, v = ufl.TrialFunction(self.V2), ufl.TestFunction(self.V2)
        self.phi_input = fem.Function(V1, name="phi_input")  # used to set phi every time 
        rho = heaviside(self.phi_input)   # expression
        sigma_u = effective_stress_u(mu=self.mat.mu, lmbda=self.mat.lmbda, u=u, rho=rho)
        eps_v = strain(v)
        pressure = fem.Constant(self.msh, (0.0, -1e6))  # downward surface load
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(pressure, v) * self.ds_load 
        self._u_sol = fem.Function(self.V2)
        self._solver = LinearSolver(comm=self.msh.comm, a=a, bcs=bcs)
        self._L_form = fem.form(L)

    def compute_displacement(self, phi: fem.Function) -> fem.Function:
        self.phi_input.x.array[:] = phi.x.array
        self.phi_input.x.scatter_forward()
        self._solver.solve(L_form=self._L_form, u=self._u_sol)
        result  = fem.Function(self.V2)
        result.x.array[:] = self._u_sol.x.array[:]
        return self._u_sol
