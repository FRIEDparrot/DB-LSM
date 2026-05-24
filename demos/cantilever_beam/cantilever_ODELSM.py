import os

from dolfinx import fem
import ufl

from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.mechanics import strain, stress_e
from cellgen.problems import ODELSMProblem, ODELSMProblemConfig
from cellgen.utils import LinearSolver


class CantileverODELSMProblem(ODELSMProblem):
    def __init__(
            self,
            config: ODELSMProblemConfig,
            elx: int = 150,
            ely: int = 50,
            hole_x: int = 12,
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
            phi0=phi0,
            config=config,
        )
        self.V2 = V2
        self.bcs = bcs
        self.ds_load = ds_load
        self.traction = fem.Constant(msh, (0.0, -1.5e6))

        # initialize the linear solver for the elasticity problem  
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        eps_u = strain(u)
        eps_v = strain(v)
        self._mu = fem.Function(V0, name="mu")
        self._lmbda = fem.Function(V0, name="lmbda")
        sigma_u = stress_e(mu=self._mu, lmbda=self._lmbda, epsilon=eps_u) 
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(self.traction, v) * self.ds_load
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=self.bcs)
        self._L_form = fem.form(L)
        self._u_sol = fem.Function(self.V2, name="displacement_solution")

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._mu.x.scatter_forward()
        self._lmbda.x.scatter_forward()

        self._solver.solve(L_form=self._L_form, u=self._u_sol) 
        return self._u_sol


