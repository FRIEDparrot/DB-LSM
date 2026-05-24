from dolfinx import fem, mesh
import ufl

from cellgen.mechanics import strain, stress_e
from cellgen.problems import ODELSMProblemConfig, ODELSMProblem
from cellgen.benchmarks import initialize_cantilever_3d
from cellgen.utils import LinearSolver

class Cantilever3D_ODELSM_Problem(ODELSMProblem):
    def __init__(self, config: ODELSMProblemConfig):
        StructuralSteel, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_3d()
        V0 = fem.functionspace(msh, ("DG", 0))
        rho0 = fem.Function(V0)
        super().__init__(
            mat=StructuralSteel, 
            msh=msh,
            V0=V0,
            V1=V1,
            rho0 = rho0,  # let it initialize
            phi0=phi0,
            config=config 
        )
        self.ds_load = ds_load
        self.V2 = V2
        self.bcs = bcs

        # here, we pre-build the linear solver to speed up the solving process
        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)

        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)
        self._u_sol = fem.Function(self.V2)

        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        eps_u = strain(u)
        eps_v = strain(v)

        sigma_u = stress_e(self._mu, self._lmbda, eps_u)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.dot(fem.Constant(self.msh, (0., -1.5e7, 0.)), v) * self.ds_load
        self._L_form =  fem.form(L)
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)

    def compute_displacement(self, mu, lmbda) -> fem.Function:
        # Create linear solver for the state equation
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._mu.x.scatter_forward()
        self._lmbda.x.scatter_forward()
        
        self._solver.solve(self._L_form, self._u_sol)
        # self._solver.solve(self._L_form, self._u_sol)
        return self._u_sol