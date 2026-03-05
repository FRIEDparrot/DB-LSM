from ast import Del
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
    dirac_delta_cp
)
from cellgen.mechanics import (
    effective_strain_energy, strain, effective_stress_phi
)
import os
os.chdir(os.path.dirname(__file__))

"""MBB Beam Example using CellGen
2D MBB beam optimization problem 
1.0m x 0.3m domain, left bottom corner fixed, roller support at right bottom corner
Subjected to a downward point load at the top-mid-point of the beam
"""

# use structural steel automatically 
L = 0.5  # Length of the beam in meters
H = 0.3  # Height of the beam in meters  
elx, ely = 50, 30  # Number of elements in x and y directions

def left_symm_line(x, Delta):
    return np.isclose(x[0], 0.0, atol=Delta)

def right_bottom_corner(x, Delta):
    return np.logical_and(np.isclose(x[0], L,atol=Delta), np.isclose(x[1], 0.0, atol=Delta))

def load_band(x, Delta):
    """
    Since point load is complex and need to reconstruct the matrix, use band load instead
    """
    return np.logical_and(np.isclose(x[0], 0, atol=0.05*L), np.isclose(x[1], H, atol=Delta))
    
class MBBProblem(LevelSetOptimProblem):
    """
    MBB beam optimization problem using level set method 
    """
    def __init__(self, 
                 msh:mesh.Mesh,
                 V0:fem.FunctionSpace,
                 config: LevelSetConfig):
        super().__init__(StructuralSteel, msh, V0, config)
        V1 = fem.functionspace(msh, ("P", 1, (msh.topology.dim, )))
        self.V1 = V1
        self.tau = fem.Constant(self.msh, (0.0, -1e5))  # downward surface load 
        self.f = fem.Constant(self.msh, (0.0, -1000.0))  # body force (-100 N/m^3 in y direction)
        self.bcs = self.create_bcs()
        
    def create_bcs(self):
        symm_line_left = mesh.locate_entities(self.msh, 1, lambda x: left_symm_line(x, self.Delta))
        self.msh.topology.create_connectivity(1, 2)
        fixed_dofs_left_x = fem.locate_dofs_topological(self.V1.sub(0), 1, symm_line_left)
        
        # all vertexes 
        right_corner_points = mesh.locate_entities(self.msh, 0, lambda x: right_bottom_corner(x, self.Delta))  
        self.msh.topology.create_connectivity(0, 2)
        fixed_dofs_right_y = fem.locate_dofs_topological(self.V1.sub(1), 0, right_corner_points)
        
        bc_left = fem.dirichletbc(
            default_scalar_type(0.0),
            fixed_dofs_left_x,
            self.V1.sub(0)
        )
        bc_right = fem.dirichletbc(
            default_scalar_type(0.0),
            fixed_dofs_right_y,
            self.V1.sub(1),
        )
        return [bc_left, bc_right]
        
    def locate_fixed_dofs(self, V0, Delta):
        left_corner_dofs = fem.locate_dofs_geometrical(V0, lambda x: left_symm_line(x, Delta))
        right_corner_dofs = fem.locate_dofs_geometrical(V0, lambda x: right_bottom_corner(x, Delta))
        load_dofs = fem.locate_dofs_geometrical(V0, lambda x:load_band(x, Delta))
        
        fixed_dofs = np.concatenate([left_corner_dofs, right_corner_dofs, load_dofs])
        return fixed_dofs
        
    def create_sdf(self):
        # Create the MBB beam geometry with holes
        x = self.msh.geometry.x
        base_rect = rectangle_cornor(x, (0.0, 0.0), (L, H))
        # ------- Define the domain to dig holes ------------- 
        domain = Region((0.0, 0.0), (L, H), dim=2)
        
        # you may try different hole placement strategies here 
        centers, radii = place_holes_spacing(domain, spacing=0.045, radius=0.01, margin=0.06) 
        sdf_array = dig_holes_2d(x, base_rect, centers, radii)
        sdf = fem.Function(self.V0)
        sdf.x.array[:] = sdf_array 
        sdf.x.scatter_forward()
        return sdf
    
    def load_function(self, phi):
        chi = fem.Function(self.V0)
        chi.interpolate(lambda x: load_band(x, self.Delta).astype(default_scalar_type))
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
        L = ufl.inner(self.f, v) * ufl.dx + chi * ufl.inner(self.tau, v) * dirac_delta_cp(phi, self.Delta) * nom_grad_phi * ufl.dx
        
        problem = LinearProblem(a, L, bcs=self.bcs)
        u = problem.solve()
        return u
    
    # =================== we can also rewrite the shape sensitivity calculation ==================
    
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
        target_volume=0.4,
        max_iterations=200,
        mu_lsm=10.0,
        velocity_factor=1.0,
        volume_penalty=10.0,
        show_live_plot=True,
    )
    # 1mm mesh size
    msh = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [L, H]], [elx, ely])
    V0 = fem.functionspace(msh, ("P", 1))
    problem = MBBProblem(msh, V0, config=config)
    problem.solve()

if __name__ == "__main__":
    main()
    