import ufl
from ufl import inner
from dolfinx import fem
import numpy as np
from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.problems import LevelSetConfig, LevelSetOptimProblem
from cellgen.mechanics import effective_stress_u, strain
from cellgen.utils import (
    heaviside, LinearSolver
)

"""
Level set Topology optimization solver 
"""
# global parameters + region load definition
def fixed_end(x):
    return np.isclose(x[0], 0.0, atol=1e-5)

def load_surface(x, Delta):
    x_at_range = np.isclose(x[0], 1, atol=Delta)
    y_at_range = np.isclose(x[1], 0.25, atol=0.02)
    in_region = np.logical_and(x_at_range, y_at_range)
    return in_region.astype(np.float64)

class CantileverBeamProblem(LevelSetOptimProblem):
    def __init__(self, config: LevelSetConfig):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example_mid(L=1.0, H=0.5, elx=100, ely=50, cond="holes")
        super().__init__(mat, msh, V1=V1, phi0=phi0, bcs=bcs, config=config)
        self.f = fem.Constant(msh, (0.0, 0.0)) # body force = density * gravity, here we give small value  
        self.traction = fem.Constant(msh, (0.0, -1.5e6)) # transaction force  1.5e6        self.ds_load = ds_load
        self.V2 = V2
        
        # initialize solver
        u, v = ufl.TrialFunction(self.V2), ufl.TestFunction(self.V2)
        self.phi_input = fem.Function(V1, name="phi_input")  # used to set phi every time
        self.rho_eff = heaviside(self.phi_input)   # expression
        sigma_u = effective_stress_u(
            mu=self.mat.mu, lmbda=self.mat.lmbda, u=u, rho=self.rho_eff,
        )
        eps_v = strain(v)
        traction = fem.Constant(msh, (0.0, -1.5e6))
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(traction, v) * ds_load
        self._u_sol = fem.Function(self.V2)
        self._solver = LinearSolver(comm=self.msh.comm, a=a, bcs=self.bcs)
        self._L_form = fem.form(L)

    def compute_structural_displacement(self, phi, *args, **kwargs) -> fem.Function:
        r"""Construct the FEM system for linear elasticity.

        ..math :: 
            a(u, v , phi) = L(v, phi) 
            \sigma (u) : \epsilon(v) * H(\Phi(x)) d\Omega = \int_{\Omega} f \cdot v d\Omega + \int_{\Gamma_N} t \cdot v 
        
        Note we need to use effective stress since the topology is defined by level set function,
            so in the void region, we use another material (void with very low stiffness) to avoid singularity.
        
        Caution: not use heaviside_smooth 
        """
        self.phi_input.x.array[:] = phi.x.array
        self.phi_input.x.scatter_forward()
        self._solver.solve(u=self._u_sol, L_form=self._L_form)
        return self._u_sol


    


# def construct_adjoint_system(w, v, u, phi, Delta, bcs: List[Any]):
#     r"""
#     Solve the adjoint displacement field w.
#     Note : 
#         J_u = \int  \sigma : epsilon(v) * H(\Phi(x)) d\Omega 
#     """
#     nom_grad_phi = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8)
#     delta_phi = dirac_delta_cp(phi, Delta)
#     chi = load_domain(Delta)
# 
#     epsilon_w = strain(w)
#     sigma_v = effective_stress(mu, lmbda, v, phi)
#     a_adj = inner(sigma_v, epsilon_w) * heaviside(phi) * ufl.dx
#     L_adj = inner(f, v) * heaviside(phi) * ufl.dx \
#         + chi * inner(traction, v) * delta_phi * nom_grad_phi * dx
#     return a_adj, L_adj
