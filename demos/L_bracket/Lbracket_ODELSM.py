import numpy as np 
from dolfinx import fem 
import ufl 

from cellgen.mechanics import strain, stress_e 
from cellgen.benchmarks import initialize_L_bracket
from cellgen.problems import ODELSMProblem, ODELSMProblemConfig
from cellgen.utils import LinearSolver

class Lbracket_ODELSM_Problem(ODELSMProblem):
    def __init__(self, config: ODELSMProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_load, design_mask = initialize_L_bracket()
        self.pressure = fem.Constant(msh, (0.0, -1e6))  # downward surface load 
        self.V2 = V2
        V0 = fem.functionspace(msh, ("DG", 0))
        
        rho0 = fem.Function(V0, name="rho0")
        rho0.interpolate(phi0)
        rho0.x.array[:] = np.where(rho0.x.array[:] >= 0.0, 1.0, 1e-3)  # initial guess for the density field
        
        super().__init__(mat=mat, msh=msh, V0=V0, V1=V1, rho0=rho0, phi0=phi0, design_mask=design_mask, config=config)

        # construct the linear solver for the state equation  
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        eps_u = strain(u)
        eps_v = strain(v)
        self._mu = fem.Function(V0, name="mu")
        self._lmbda = fem.Function(V0, name="lmbda")
        sigma_u = stress_e(mu=self._mu, lmbda=self._lmbda, epsilon=eps_u) 
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(self.pressure, v) * ds_load
        self._solver  = LinearSolver(comm=msh.comm, a=a, bcs=bcs)
        self._L_form = fem.form(L)
        self._u_sol = fem.Function(self.V2, name="u_sol")

    def compute_displacement(self, mu, lmbda):
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._mu.x.scatter_forward()
        self._lmbda.x.scatter_forward() 
        
        self._solver.solve(L_form=self._L_form, u=self._u_sol)
        return self._u_sol
