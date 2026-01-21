from dolfinx import mesh, fem, io
from cellgen.plot.save_files import save_function_to_file
from cellgen.utils.integrate_functions import dirac_delta_cp, heaviside_cubic
from cellgen.mechanics import strain, stress_u
from cellgen.material import MaterialProperty
from cellgen.utils.level_set_helper import reinitialize_level_set
import ufl
import numpy as np 
from mpi4py import MPI
from typing import List, Any
from dolfinx.fem.petsc import LinearProblem
import os 

"""
This file solutes simple cantile beam under traction load in face case 
    in different variation forms. 
    
1. Standard form with Neumann BCs (using facet integrals)
    .. math :: 
        a(u, v , phi) = L(v, phi) 
        \sigma (u) : \epsilon(v) * H(\Phi(x)) d\Omega = 
        \int_{\Omega} f \cdot v d\Omega + \int_{\Gamma} t \cdot v * ds

2. Variation form using Dirac delta function to impose traction BCs
    .. math :: 
        a(u, v , phi) = L(v, phi) 
        \sigma (u) : \epsilon(v) * H(\Phi(x)) d\Omega = 
        \int_{\Omega} f \cdot v d\Omega + \int_{\Omega} (t \cdot v) \delta(\Phi(x)) |\nabla \Phi(x)| d\Omega

Here we need to use the one-sided dirac delta function for the second integral
"""

os.chdir(os.path.dirname(__file__))

cx, cy = 0.5, 0.0
hx, hy = 0.5, 0.15
elx, ely = 200, 80  # Increase mesh resolution for better delta function approximation

# Create mesh
msh = mesh.create_rectangle(MPI.COMM_WORLD, [[cx-hx, cy-hy], [cx + hx, cy + hy]], [elx, ely])

V0 = fem.functionspace(msh, ("CG", 2))
V1 = fem.functionspace(msh, ("CG", 2, (msh.topology.dim,)))

# Add CG1 function space for output
V1_output = fem.functionspace(msh, ("CG", 1, (msh.topology.dim,)))

# Calculate mesh size and get min mesh size
h = fem.Function(V0) 
h_expr = ufl.CellDiameter(msh) 
h.interpolate(fem.Expression(h_expr, V0.element.interpolation_points())) 
h_min = np.min(h.x.array)
Delta = 2.0 * h_min  # Slightly larger regularization width
f = fem.Constant(msh, (0.0, 0.0)) # body force = density * gravity  
traction = fem.Constant(msh, (0.0, -1.5e6)) # transaction force  

E = 200e9
nu = 0.3
mat_prop = MaterialProperty(E=E, nu=nu)
mu, lmbda = mat_prop.mu, mat_prop.lmbda

def boundary_load_region(x):
    at_xrange = np.logical_and(x[0] >= 0.9, x[0] <= 1.0)
    return np.logical_and(np.isclose(x[1], cy - hy, atol=1e-5), at_xrange)

boundary_facets = mesh.locate_entities_boundary(msh, dim=msh.topology.dim - 1, marker=boundary_load_region)
marked_values = np.full_like(boundary_facets, 1, dtype=np.int32)
facet_tag = mesh.meshtags(msh, msh.topology.dim -1, boundary_facets, marked_values) 

ds_load = ufl.Measure("ds", domain=msh, subdomain_data=facet_tag)
fixed_facets = mesh.locate_entities_boundary(msh, dim=msh.topology.dim - 1,
                                    marker=lambda x: np.isclose(x[0], cx - hx))

fixed_dofs = fem.locate_dofs_topological(
    V1, 
    entity_dim=msh.topology.dim - 1, 
    entities=fixed_facets)
fixed_bc = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_dofs, V1)
bcs = [fixed_bc]


def beam_sdf(x):
    """
    True signed Euclidean distance function for the rectangle
    [0, 1] x [-0.15, 0.15].
    Negative inside, positive outside.
    """
    x_arr = np.asarray(x)
    qx = np.abs(x_arr[0] - cx) - hx
    qy = np.abs(x_arr[1] - cy) - hy
    
    # Outside distance (Euclidean) 
    outside = np.sqrt(np.maximum(qx, 0.0)**2 + np.maximum(qy, 0.0)**2)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside

def construct_fem_system(u, v, phi):
    r"""Construct the FEM system for linear elasticity.
    
    ..math :: 
        a(u, v , phi) = L(v, phi) 
        \sigma (u) : \epsilon(v) * H(\Phi(x)) d\Omega = \int_{\Omega} f \cdot v d\Omega + \int_{\Gamma_N} t \cdot v * ds
    """
    sigma_u = stress_u(lmbda, mu, u)
    epsilon_v = strain(v)
    
    # a should have no 0.5 coefficient, this is very essential !!!  
    a = ufl.inner(sigma_u, epsilon_v) * heaviside_cubic(phi, Delta) * ufl.dx
    L = ufl.inner(f, v) * heaviside_cubic(phi, Delta) * ufl.dx \
        + ufl.inner(traction, v) * ds_load(1)
    return a, L

chi = fem.Function(V0)
def chi_expr(x):
    at_xrange = np.logical_and(x[0] >= 0.9, x[0] <= 1.0)
    # Extend slightly into the domain with a smooth function
    at_yrange = np.isclose(x[1], cy - hy, atol=Delta)
    in_region = np.logical_and(at_xrange, at_yrange)
    return in_region.astype(np.float64)
chi.interpolate(chi_expr)

def construct_fem_by_delta(u, v, phi):
    r"""Construct the FEM system using Dirac delta function.
    
    ∫_Γ t·v ds = ∫_Ω (t·v) δ(φ)|∇φ| dΩ
    where t is extended from the boundary into a volumetric field.
    """
    epsilon_v = strain(v)
    sigma_u = stress_u(mu, lmbda, u)
    a = ufl.inner(sigma_u, epsilon_v) * heaviside_cubic(phi, Delta) * ufl.dx  
    grad_phi = ufl.grad(phi)
    norm_grad_phi = ufl.sqrt(ufl.dot(grad_phi, grad_phi) + 1e-12) 
        
    # Use smoother delta function (cubic instead of basic)
    delta_phi = dirac_delta_cp(phi, Delta)
    
    # The traction should be applied in the normal direction at the boundary
    L = ufl.inner(f, v) * heaviside_cubic(phi, Delta) * ufl.dx \
        + chi * ufl.inner(traction, v) * delta_phi * norm_grad_phi * ufl.dx 
    return a, L

u = ufl.TrialFunction(V1)
v = ufl.TestFunction(V1)
phi = fem.Function(V0) 
phi.interpolate(lambda x :-beam_sdf(x))

W = fem.functionspace(msh, ("DG", 0))
grad_phi_norm = fem.Function(W)
grad_phi_expr = ufl.sqrt(ufl.dot(ufl.grad(phi), ufl.grad(phi)))
grad_phi_norm_proj = fem.Expression(grad_phi_expr, W. element.interpolation_points())
grad_phi_norm. interpolate(grad_phi_norm_proj)
print(f"|∇φ| statistics:")
print(f"  Min: {np.min(grad_phi_norm.x.array):.6f}")
print(f"  Max: {np.max(grad_phi_norm.x.array):.6f}")
print(f"  Mean: {np.mean(grad_phi_norm.x.array):.6f}") 


phi, _ = reinitialize_level_set(phi, nsteps=200, verbose=False)  # More reinit steps for better SDF
a, L = construct_fem_system(u, v, phi)
problem = LinearProblem(a, L, bcs=bcs, petsc_options={"pc_type": "lu"})
u_sol = problem.solve()

# Interpolate to CG1 for output
u_sol_output = fem.Function(V1_output)
u_sol_output.interpolate(u_sol)
save_function_to_file(u_sol_output, "validate_variation_form_solution.xdmf", "u_sol")

a_delta, L_delta = construct_fem_by_delta(u, v, phi)
problem_delta = LinearProblem(a_delta, L_delta, bcs=bcs, petsc_options={"pc_type": "lu"})
u_sol_delta = problem_delta.solve()

# Interpolate to CG1 for output
u_sol_delta_output = fem.Function(V1_output)
u_sol_delta_output.interpolate(u_sol_delta)
save_function_to_file(u_sol_delta_output, "validate_variation_form_solution_delta.xdmf", "u_sol_delta")
