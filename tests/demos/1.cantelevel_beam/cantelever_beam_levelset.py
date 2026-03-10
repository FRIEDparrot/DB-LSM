import ufl
from ufl import grad, dx, inner
from dolfinx import fem
import numpy as np
import os
from dolfinx.fem.petsc import LinearProblem
from cellgen.problems import initialize_cantilever_problem
from cellgen.sdf import reinitialize_level_set
from cellgen.top import LevelSetConfig, LevelSetOptimProblem
from cellgen.mechanics import effective_stress_u, strain
from cellgen.utils import (
    heaviside,
    dirac_delta_cp
)

os.chdir(os.path.dirname(__file__)) 

"""
Level set Topology optimization solver 
"""
# global parameters + region load definition
elx, ely = 70, 30    # elements in x and y direction

def fixed_end(x):
    return np.isclose(x[0], 0.0, atol=1e-6)

def load_surface(x, Delta):
    x_at_range = np.isclose(x[0], 0.7, atol=Delta)
    y_at_range = np.isclose(x[1], 0.15, atol=0.03)
    in_region = np.logical_and(x_at_range, y_at_range)
    return in_region.astype(np.float64)

class CantileverBeamProblem(LevelSetOptimProblem):
    def __init__(self, config):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_problem(L=0.7, H=0.3, elx=elx, ely=ely)
        super().__init__(mat, msh, V0=V1, phi0=phi0, config=config)
        self.f = fem.Constant(msh, (0.0, 0.0)) # body force = density * gravity, here we give small value  
        self.traction = fem.Constant(msh, (0.0, -1.5e6)) # transaction force  1.5e6        self.ds_load = ds_load
        self.V2 = V2
        self.bcs = bcs
        self.ds_load = ds_load
        
    def locate_fixed_dofs(self, V0, Delta):
        fixed_dofs = fem.locate_dofs_geometrical(
            V0,
            lambda x: np.logical_or(fixed_end(x), load_surface(x, Delta))
        )
        return fixed_dofs

    def compute_structural_displacement(self, phi, *args, **kwargs) -> fem.Function:
        r"""Construct the FEM system for linear elasticity.

        ..math :: 
            a(u, v , phi) = L(v, phi) 
            \sigma (u) : \epsilon(v) * H(\Phi(x)) d\Omega = \int_{\Omega} f \cdot v d\Omega + \int_{\Gamma_N} t \cdot v 
        
        Note we need to use effective stress since the topology is defined by level set function,
            so in the void region, we use another material (void with very low stiffness) to avoid singularity.
        """
        u = ufl.TrialFunction(self.V2)  # displacement field
        v = ufl.TestFunction(self.V2)
        mat = self.mat
        epsilon_v = strain(v)

        # transform the level-set into rho function
        rho = heaviside(phi)
        sigma_u = effective_stress_u(mat.mu, mat.lmbda, rho, u)

        # compute a and L (since we don't remove ds_load, use it)
        a = inner(sigma_u, epsilon_v) * ufl.dx
        L = inner(self.f * rho, v)  * ufl.dx \
            + inner(self.traction, v) * self.ds_load   # rho * g * dx + f * v * ds

        problem = LinearProblem(a, L, petsc_options_prefix="basic_linear_problem", bcs=self.bcs)
        u_sol = problem.solve()
        return u_sol

def solve_optimization():
    # define a material property, create mesh and SDF function
    config =  LevelSetConfig(
        target_volume=0.3,
        max_iterations=50,
        mu_lsm=10.0,
        velocity_factor=2.5,
        result_dir="level_set_optim_results/",
        apply_helmholtz_filter=True,
        helmholtz_filter_alpha=0.1,
        apply_sensitivity_filter=True,
        save_levelset_image=True,
        show_live_plot=True,
    )
    
    problem  = CantileverBeamProblem(config=config)
    problem.solve()
    
if __name__ == "__main__": 
    solve_optimization()
    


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
