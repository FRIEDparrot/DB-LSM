import ufl
from ufl import grad, dx, inner
from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import os
from dolfinx.fem.petsc import LinearProblem

from cellgen.top import LevelSetConfig, LevelSetOptimProblem
from cellgen.materials import MaterialProperty
from cellgen.sdf import rectangle_center, dig_holes_2d
from cellgen.mechanics import effective_stress_phi, strain 
from cellgen.sdf.msc import place_holes_spacing
from cellgen.utils import (
    Region,
    heaviside,
    heaviside_smooth,
    dirac_delta_cp
)

os.chdir(os.path.dirname(__file__)) 

"""
Level set Topology optimization solver 
"""
# global parameters + region load definition 
cx, cy = 0.25, 0.0
hx, hy = 0.25, 0.15 
elx, ely = 70, 50    # elements in x and y direction

def fixed_end(x):
    return np.isclose(x[0], cx-hx, atol=1e-8)

def load_surface(x, Delta):
    x_at_range = np.isclose(x[0], cx+hx, atol=Delta)
    y_at_range = np.isclose(x[1], cy, atol=Delta)
    in_region = np.logical_and(x_at_range, y_at_range)
    return in_region.astype(np.float64)

class CantilevelBeamProblem(LevelSetOptimProblem):
    def __init__(self, mat, msh, config):
        V0 = fem.functionspace(msh, ("Lagrange", 1))  # function space for level set phi and V_n  
        super().__init__(mat, msh, V0=V0, config=config)
        self.f = fem.Constant(msh, (0.0, 0.0)) # body force = density * gravity, here we give small value  
        self.traction = fem.Constant(msh, (0.0, -1.5e6)) # transaction force  1.5e6
        
        self.V1 = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim, ))) # function space for U
        fixed_bnd_dofs = fem.locate_dofs_geometrical(self.V1, fixed_end)
        fixed_bc = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_bnd_dofs, self.V1)
        self.fixed_bcs = [fixed_bc]

    def locate_fixed_dofs(self, V0, Delta):
        # CAUTION: the "fixed dofs should be set corresponding to self.Delta"
        # so we use a function here to locate the dofs    
        fixed_dofs = fem.locate_dofs_geometrical(
            V0, 
            lambda x: np.logical_or(fixed_end(x), load_surface(x, Delta))
        )
        return fixed_dofs
    
    def create_sdf(self):
        holes_domain = Region([cx-hx, cy-hy, cx+hx, cy+hy],  dim=2)
        centers, radii = place_holes_spacing(holes_domain, spacing=0.05, radius=0.01, margin=0.05)
        # get the coordinates of mesh to evaluate SDF
        x = self.msh.geometry.x
        sdf_init_expr = rectangle_center(x, np.array([cx, cy]), np.array([2*hx, 2*hy]))
        sdf_with_holes = ufl.as_vector(dig_holes_2d(x, sdf_init_expr, centers, radii))
        sdf = fem.Function(self.V0)
        sdf.x.array[:] = sdf_with_holes
        sdf.x.scatter_forward()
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
        
        Note we need to use effective stress since the topology is defined by level set function,
            so in the void region, we use another material (void with very low stiffness) to avoid singularity.
        """
        mat = self.mat
        u = ufl.TrialFunction(self.V1)  # displacement field
        v = ufl.TestFunction(self.V1)
        
        epsilon_v = strain(v)
        sigma_u = effective_stress_phi(mat.mu, mat.lmbda, u, phi)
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

def default_levelset_conf():
    return LevelSetConfig(
        target_volume=0.4,
        max_iterations=250,
        mu_lsm=10.0,
        velocity_factor=0.5,
        result_dir="./level_set_optim_results/",
        apply_helmholtz_filter=False,
        apply_sensitivity_filter=True,
        sensitivity_filter_radius=0.03,
        sensitivity_filter_p=2,
        save_levelset_image=False,
        show_live_plot=True,
    )

def levelset_helmholtz_conf():
    config = LevelSetConfig(
        target_volume=0.4,
        max_iterations=250,
        mu_lsm=2.0,
        velocity_factor=0.5,  # less speed since smoothing make convergence quicker
        tol=1e-6,
        result_dir="./level_set_helmholtz/",
        apply_helmholtz_filter=True,
        helmholtz_filter_alpha=0.01,
        helmholtz_apply_times=1,
        apply_sensitivity_filter=False,
        save_levelset_image=True,
    )
    return config

def sensitivity_filter_conf():
    config = LevelSetConfig(
        target_volume=0.4,
        max_iterations=250,
        mu_lsm=2.0,
        velocity_factor=0.25, # less speed since smoothing make convergence quicker
        result_dir="./level_set_sens_filter/",
        apply_helmholtz_filter=False,
        apply_sensitivity_filter=True,
        sensitivity_filter_radius=1.0,
        sensitivity_filter_p=2,
        tol=1e-6,
        save_levelset_image=True,
    )
    return config

def main():
    # define a material property, create mesh and SDF function
    mat = MaterialProperty(E=200e9, nu=0.3) 
    msh = mesh.create_rectangle(MPI.COMM_WORLD, [[cx-hx, cy-hy], [cx + hx, cy + hy]], [elx, ely])    
    
    config = default_levelset_conf()
    # config.max_iterations = 3  # performance test with 3 iterations only 
    
    problem  = CantilevelBeamProblem(mat, msh, config=config)
    problem.solve()
    # import cProfile
    # cProfile.runctx("problem.solve()", globals(), locals(), "profile_levelset.prof")
    
if __name__ == "__main__": 
    main()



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
