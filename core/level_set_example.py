from math import e
import ufl
from ufl import (
    FunctionSpace, TrialFunction, TestFunction,
    grad, div, dx, inner, conditional, lt, gt, Constant, atan, pi,
)
from dolfinx import fem, mesh, io 
from dolfinx.fem import (
    FunctionSpace, Function, assemble_scalar, 
)
from dolfinx.fem.petsc import (assemble_matrix, LinearProblem)
from mpi4py import MPI
from petsc4py import PETSc 
import numpy as np
import os
from typing import List, Any, Tuple
from cellgen.top import (
    LevelSetConfig, 
    LevelSetOptimProblem,
)
from dolfinx.fem.petsc import (
    LinearProblem,
)

from cellgen.material import MaterialProperty
from cellgen.sdf import rectangle_center, dig_holes_2d
from cellgen.mechanics import effective_strain_energy, effective_stress, mises_stress, strain, strain_energy, stress
from cellgen.plot.save_files import save_expr_to_file, save_function_to_file
from cellgen.sdf.msc import place_holes_by_spacing
from cellgen.utils import (
    Domain,
    heaviside, 
    dirac_delta_cp,
    reinitialize_level_set,
    min_mesh_size,
)

os.chdir(os.path.dirname(__file__)) 

"""
Level set Topology optimization solver 
"""
# global parameters + region load definition 
cx, cy = 0.25, 0.0
hx, hy = 0.25, 0.15 
elx, ely = 70, 40 # elements in x and y direction

def fixed_end(x):
    return np.isclose(x[0], cx-hx, atol=1e-8)

def load_surface(x, Delta):
    x_at_range = np.logical_and(x[0] >= 0.4, x[0] <= 0.5)
    y_at_range = np.isclose(x[1], cy-hy, atol=Delta)
    in_region = np.logical_and(x_at_range, y_at_range)
    return in_region.astype(np.float64)

class CantilevelBeamProblem(LevelSetOptimProblem):
    def __init__(self, mat, msh, config):
        V0 = fem.functionspace(msh, ("Lagrange", 1))  # function space for level set phi and V_n
        h_min = min_mesh_size(msh)
        # **NOTE** : a common pitfall is following code, which leads wrong locate of dofs  
        # locate_dofs_geometrical(V0, np.logical_or(fixed_end, lambda x: load_surface(x, 1.0 * h_min)))
        fixed_dofs = fem.locate_dofs_geometrical(
            V0, lambda x:np.logical_or(fixed_end(x), load_surface(x, 1.0 * h_min))
        )
        super().__init__(mat, msh, V0=V0, fixed_dofs=fixed_dofs, config=config)
        
        self.f = fem.Constant(msh, (0.0, 0.0)) # body force = density * gravity, here we give small value  
        self.traction = fem.Constant(msh, (0.0, -1.5e6)) # transaction force  1.5e6
        
        self.V1 = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim, ))) # function space for U
        fixed_bnd_dofs = fem.locate_dofs_geometrical(self.V1, fixed_end)
        fixed_bc = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_bnd_dofs, self.V1)
        self.fixed_bcs = [fixed_bc]
    
    def create_sdf(self):
        holes_domain = Domain([cx-hx, cy-hy, cx+hx, cy+hy],  dim=2)
        centers, radii = place_holes_by_spacing(holes_domain, target_spacing=0.05, radius=0.01, margin=0.05)
        # get the coordinates of mesh to evaluate SDF
        x = self.msh.geometry.x
        sdf_init_expr = rectangle_center(x, np.array([cx, cy]), np.array([2*hx, 2*hy]))
        sdf_with_holes = ufl.as_vector(dig_holes_2d(x, sdf_init_expr, centers, radii))
        sdf = fem.Function(self.V0)
        sdf.x.array[:] = sdf_with_holes
        return sdf
    
    def load_domain(self):
        chi = fem.Function(self.V0)
        chi.interpolate(lambda x: load_surface(x, self.Delta))
        return chi
    
    def compute_structural_displacement(self, phi) -> fem.Function:
        r"""Construct the FEM system for linear elasticity.

        ..math :: 
            a(u, v , phi) = L(v, phi) 
            \sigma (u) : \epsilon(v) * H(\Phi(x)) d\Omega = \int_{\Omega} f \cdot v d\Omega + \int_{\Gamma_N} t \cdot v 
        """
        mat = self.mat
        u = ufl.TrialFunction(self.V1)  # displacement field
        v = ufl.TestFunction(self.V1)
        
        epsilon_v = strain(v)
        sigma_u = effective_stress(mat.mu, mat.lmbda, u, phi)
        a = inner(sigma_u, epsilon_v) * heaviside(phi) * ufl.dx
        
        # We can use integration over delta function instead of boundary integral
        nom_grad_phi = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-12)
        delta_phi = dirac_delta_cp(phi, self.Delta)
        chi = self.load_domain()
        L = inner(self.f, v) * heaviside(phi) * ufl.dx \
            + chi * inner(self.traction, v) * delta_phi * nom_grad_phi * dx 
        problem = LinearProblem(a, L, bcs=self.fixed_bcs)
        u_sol = problem.solve()
        return u_sol
        
def main():
    # define a material property
    mat = MaterialProperty(E=200e9, nu=0.3)
    # Create mesh and SDF function 
    msh = mesh.create_rectangle(MPI.COMM_WORLD, [[cx-hx, cy-hy], [cx + hx, cy + hy]], [elx, ely])    
    config = LevelSetConfig(
        target_volume=0.4,
        max_iterations=200,
        mu_lsm=10.0,
    )
    problem  = CantilevelBeamProblem(mat, msh, config=config)
    problem.solve()
    
if __name__ == "__main__": 
    main()



# def construct_adjoint_system(w, v, u, phi, Delta, bcs: List[Any]):
#     r"""
#     Solve the adjoint displacement field w.
    
#     ..math :: 
#         a(v, w, phi) = <J_u(u, phi), v>  
#         a = \int_{\Omega} \sigma(v) : 1/2 * \epsilon(w) * H(\Phi(x)) d\Omega 
#         L = \int_{\Omega} f \cdot v * H(\Phi(x)) d\Omega + \int_{\Gamma_N} t \cdot v * H(\Phi(x)) d\Gamma_N 
        
#     Note : 
#         J_u = \int  \sigma : epsilon(v) * H(\Phi(x)) d\Omega 
#     """
#     nom_grad_phi = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8)
#     delta_phi = dirac_delta_cp(phi, Delta)
#     chi = load_domain(Delta)
    
#     epsilon_w = strain(w)
#     sigma_v = effective_stress(mu, lmbda, v, phi) # 2.0 * mu_eff * epsilon_v + lmbda_eff * div(v) * ufl.Identity(len(v)) 

#     a_adj = inner(sigma_v, epsilon_w) * heaviside(phi) * ufl.dx
#     L_adj = inner(f, v) * heaviside(phi) * ufl.dx \
#         + chi * inner(traction, v) * delta_phi * nom_grad_phi * dx
#     return a_adj, L_adj
