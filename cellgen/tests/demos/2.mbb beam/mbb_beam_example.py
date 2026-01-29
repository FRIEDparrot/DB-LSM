from dolfinx.fem.petsc import LinearProblem
from dolfinx import mesh, fem, default_scalar_type
from mpi4py import MPI
import numpy as np
import ufl

from cellgen.materials import StructuralSteel
from cellgen.sdf import (
    rectangle_cornor,
    dig_holes_2d,
    place_holes_spacing,
)
from cellgen.top import (
    LevelSetConfig,
    LevelSetOptimProblem, 
)
from cellgen.utils import (
    Region,
    heaviside,
    dirac_delta_cp
)
from cellgen.mechanics import (
    effective_strain_energy, strain, stress_u, effective_stress_phi
)
import os
os.chdir(os.path.dirname(__file__))

"""MBB Beam Example using CellGen
2D MBB beam optimization problem 
1.0m x 0.3m domain, left bottom corner fixed, roller support at right bottom corner
Subjected to a downward point load at the top-mid-point of the beam
"""

# Define material properties 
E = 210e9  # Young's modulus in Pascals 
nu = 0.3   # Poisson's ratio 
rho =7800  # Density in kg/m^3 
L = 1.0  # Length of the beam in meters
H = 0.3  # Height of the beam in meters 
Delta = 0.05   # depend on mesh size

def left_bottom_cornor(x):
    xtol = Delta  # just set to mesh size
    ytol = 0.25 * H  # load at range
    return np.logical_and(np.isclose(x[0], 0.0, atol=xtol), np.isclose(x[1], 0.0, atol=ytol))

def right_bottom_cornor(x):
    xtol = 0.1 * L  # load at range
    ytol = Delta  # just set to mesh size
    return np.logical_and(np.isclose(x[0], L,atol=xtol), np.isclose(x[1], 0.0, atol=ytol))

def load_band(x):
    """
    Since point load is complex and need to reconstruct the matrix, use band load instead
    """
    return np.logical_and(np.isclose(x[0], L / 2, atol=0.05*L), np.isclose(x[1], H, atol=Delta))
    
class MBBProblem(LevelSetOptimProblem):
    def __init__(self, 
                 msh:mesh.Mesh,
                 config: LevelSetConfig):
        V0 = fem.functionspace(msh, ("P", 1)) 
        V1 = fem.functionspace(msh, ("P", 1, (msh.topology.dim, )))
        self.Delta_f = Delta 
        fixed_phi = fem.locate_dofs_geometrical(V0, lambda x:
            left_bottom_cornor(x).astype(bool) | right_bottom_cornor(x).astype(bool) | load_band(x).astype(bool)
        )
        super().__init__(StructuralSteel, msh, V0, fixed_phi, config)
        
        self.V1 = V1
        # locate the left bottom corner and right bottom corner for fixed boundary conditions 
        fixed_dofs_left = fem.locate_dofs_geometrical(V1, left_bottom_cornor)
        bc_left = fem.dirichletbc(
            np.array([0.0, 0.0], dtype=np.float64),
            fixed_dofs_left, V1
        )
        rb_facets = mesh.locate_entities_boundary(msh, msh.topology.dim - 1, right_bottom_cornor) 
        fixed_dofs_right_y = fem.locate_dofs_topological(V1.sub(1), msh.topology.dim - 1, rb_facets)
        bc_right = fem.dirichletbc(
            default_scalar_type(0.0),
            fixed_dofs_right_y,
            V1.sub(1),
        )
        self.fixed_boundary_bcs = [bc_left, bc_right]
        self.tau = fem.Constant(self.msh, (0.0, -1e5))  # downward surface load 
        self.f = fem.Constant(self.msh, (0.0, -100.0))  # body force (-100 N/m^3 in y direction)
        
    def create_sdf(self):
        # Create the MBB beam geometry with holes
        x = self.msh.geometry.x
        base_rect = rectangle_cornor(x, (0.0, 0.0), (L, H))
        # ------- Define the domain to dig holes ------------- 
        domain = Region((0.15, 0.05, L-0.15, H-0.05), dim=2)
        
        # you may try different hole placement strategies here 
        centers, radii = place_holes_spacing(domain, spacing=0.12, radius=0.015, margin=0.09) 
        sdf_array = dig_holes_2d(x, base_rect, centers, radii)
        sdf = fem.Function(self.V0)
        sdf.x.array[:] = sdf_array
        return sdf
    
    def load_function(self, phi):
        chi = fem.Function(self.V0)
        chi.interpolate(lambda x: load_band(x).astype(default_scalar_type))
        return chi
    
    def compute_structural_displacement(self, phi):
        """
        Caution : 
            use delta function to replace dS to avoid,  
            
         dirac_delta_cp()
        """
        u = ufl.TrialFunction(self.V1)
        v = ufl.TestFunction(self.V1)
        material = StructuralSteel
        mu, lmbda = material.mu, material.lmbda
        sigma_u =  effective_stress_phi(mu, lmbda, u, phi)
        epsilon_v = strain(v)
        
        nom_grad_phi = ufl.sqrt(ufl.inner(ufl.grad(phi), ufl.grad(phi)) + 1e-12)
        chi = self.load_function(phi) 
        
        a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        L = ufl.inner(self.f, v) * ufl.dx + chi * ufl.inner(self.tau, v) * dirac_delta_cp(phi, self.Delta_f) * nom_grad_phi * ufl.dx
        
        problem = LinearProblem(a, L, bcs=self.fixed_boundary_bcs)
        u = problem.solve()
        return u
      
    # def compute_shape_sensitivity(self, u, phi):
    #     r"""
    #     \beta (u, w, \Phi ) = F (u) + p w - \tau w \kappa - \sigma (u): \varepsilon (w) 
    #     Where :  
    #     F(u) = sigma(u) : epsilon(u)
    #     """
    #     mu, lmbda = self.mat.mu, self.mat.lmbda
        
    #     w = self.solve_adjoint_problem(u, phi)
        
    #     sigma_u = effective_stress(mu, lmbda, u, phi)
    #     epsilon_u = strain(u)
        
    #     F = ufl.inner(sigma_u, epsilon_u)
    #     nom_grad_phi = ufl.sqrt(ufl.inner(ufl.grad(phi), ufl.grad(phi)) + 1e-12)
    #     curvature = ufl.div(ufl.grad(phi) / nom_grad_phi)
    #     chi = self.load_function(phi)
    #     beta = F - ufl.inner(sigma_u, strain(w)) - chi * ufl.inner(self.tau, w) * curvature
    #     return beta
    
    def solve_adjoint_problem(self, u, phi)-> fem.Function:
        r"""
        Solve the adjoint problem, J is the strain energy 
        #     ..math :: 
        # a(v, w, phi) = <J_u(u, phi), v>  
        # a = \int_{\Omega} \sigma(v) : 1/2 * \epsilon(w) * H(\Phi(x)) d\Omega 
        # L = <J_u(u, phi), v> 
        # where :
        # d \Gamma_N = \delta_{\epsilon}(\Phi(x)) * |\nabla \Phi(x)| d\Omega
        """
        w = ufl.TrialFunction(self.V1)
        v = ufl.TestFunction(self.V1)
        mu, lmbda = self.mat.mu, self.mat.lmbda
        
        a_adj = effective_strain_energy(mu, lmbda, phi, v, w)
        L_adj = effective_strain_energy(mu, lmbda, phi, u, v)
        
        problem = LinearProblem(a_adj, L_adj, bcs=self.fixed_boundary_bcs)
        w_sol = problem.solve()
        return w_sol 
        
def main():
    config = LevelSetConfig(
        target_volume=0.35,
        max_iterations=250,
        mu_lsm=10.0,
        velocity_factor=0.25,
        volume_penalty=100.0,
    )
    # 1mm mesh size
    msh = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [L, H]], [100, 30])
    problem = MBBProblem(msh=msh, config=config)
    problem.solve()

if __name__ == "__main__":
    main()
    