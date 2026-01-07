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

from cellgen.core.material import MaterialProperty
from cellgen.core.mechanical import mises_stress, strain, strain_energy, stress
from cellgen.plot.save_files import save_expr_to_file, save_function_to_file
from cellgen.utils.level_set_helper import reinitialize_level_set
from cellgen.utils.utils_functions import (
    heaviside_cubic, 
    dirac_delta_cubic_plus,
)

os.chdir(os.path.dirname(__file__)) 

"""
Level set Topology optimization solver - FIXED VERSION
Key fixes:
1. Corrected sensitivity formula: σ(u):ε(w) instead of σ(u):ε(u)
2. Added load surface protection
3. Fixed adjoint system
"""


class LevelSetOptimization:
    pass

mat_prop = MaterialProperty(E=200e9, nu=0.3)
mu, lmbda = mat_prop.mu, mat_prop.lmbda

cx, cy = 0.5, 0.0
hx, hy = 0.5, 0.15
elx, ely = 150, 60
# Create mesh
msh = mesh.create_rectangle(MPI.COMM_WORLD, [[cx-hx, cy-hy], [cx + hx, cy + hy]], [elx, ely])
f = fem.Constant(msh, (0.0, -1000.0)) # body force = density * gravity  
traction = fem.Constant(msh, (0.0, -1.5e6)) # transaction force  
# Locate boundary facets for load application
tdim = msh.topology.dim
fdim = tdim - 1
msh.topology.create_connectivity(fdim, tdim)
V = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim, ))) # function space for U 
V_phi = fem.functionspace(msh, ("Lagrange", 1))  # function space for level set phi and V_n 

def load_domain_expr(x, Delta):
    """Load application region - EXTENDED for better connectivity"""
    x_at_range = np.logical_and(x[0] >= 0.85, x[0] <= 1.0)  # Wider region
    y_at_range = np.isclose(x[1], cy - hy, atol=Delta)
    in_region = np.logical_and(x_at_range, y_at_range)
    return in_region.astype(np.float64) 

def load_domain(Delta):
    """Load application region for integration"""
    chi = fem.Function(V_phi) 
    def chi_expr(x):
        # Keep narrow for traction application
        x_at_range = np.logical_and(x[0] >= 0.9, x[0] <= 1.0)
        y_at_range = np.isclose(x[1], cy - hy, atol=Delta)
        in_region = np.logical_and(x_at_range, y_at_range)
        return in_region.astype(np.float64)
    chi.interpolate(chi_expr)
    return chi

def support_domain_expr(x):
    """Support region - protect material near fixed end"""
    # Protect a wider region near the support
    x_at_range = np.logical_and(x[0] >= cx - hx, x[0] <= cx - hx + 0.15)
    return x_at_range.astype(np.float64)

def critical_path_expr(x, Delta):
    """
    Protect critical load paths connecting load to support.
    This creates a minimum material corridor.
    """
    # Protect top and bottom edges more aggressively
    near_top = np.abs(x[1] - (cy + hy)) < 3.0 * Delta
    near_bottom = np.abs(x[1] - (cy - hy)) < 3.0 * Delta
    
    # Protect regions near supports and loads
    near_support = x[0] < cx - hx + 0.1
    near_load = x[0] > cx + hx - 0.2
    
    critical = np.logical_or(
        np.logical_and(near_bottom, near_load),  # Bottom-right (load area)
        np.logical_and(near_support, np.logical_or(near_top, near_bottom))  # Support area
    )
    
    return critical.astype(np.float64)

def beam_sdf(x):
    """
    True signed Euclidean distance function for the rectangle
    [0, 1] x [-0.15, 0.15].
    Negative inside, positive outside.
    """
    x_arr = np.asarray(x)
    if x_arr.ndim == 1:
        qx = np.abs(x_arr[0] - cx) - hx
        qy = np.abs(x_arr[1] - cy) - hy
    else:
        qx = np.abs(x_arr[:, 0] - cx) - hx
        qy = np.abs(x_arr[:, 1] - cy) - hy
    # Outside distance (Euclidean)
    outside = np.sqrt(np.maximum(qx, 0.0)**2 + np.maximum(qy, 0.0)**2)

    # Inside distance (negative)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside

def circle_sdf(x, center, radius):
    """
    Signed distance to a circle (negative inside).
    x: (N, 2) or (N, 3) array of coordinates (for 2D, z is ignored)
    center: (cx, cy)
    radius: float
    """
    dx = x[:, 0] - center[0]
    dy = x[:, 1] - center[1]
    return np.sqrt(dx*dx + dy*dy) - radius

def place_holes_grid(x_holes, y_holes, radius=None, margin=0.05):
    """
    Place holes on a uniform grid inside the beam.
    - x_holes, y_holes: counts along x and y.
    - radius: if None, choose 40% of the minimum spacing.
    - margin: clearance from beam boundary.
    Returns: centers (N,2), radii (N,)
    """
    xs = np.linspace(cx - hx + margin, cx + hx - margin, x_holes)
    ys = np.linspace(cy - hy + margin, cy + hy - margin, y_holes)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    centers = np.stack([X.ravel(), Y.ravel()], axis=-1)

    # spacing
    dx = xs[1] - xs[0] if x_holes > 1 else (2 * (hx - margin))
    dy = ys[1] - ys[0] if y_holes > 1 else (2 * (hy - margin))
    if radius is None:
        radius = 0.4 * min(dx, dy) * 0.5  # conservative

    radii = np.full(len(centers), radius)
    return centers, radii

def combined_sdf(x, hole_centers, hole_radii) -> np.ndarray:
    r"""
    Combine beam and holes into a single SDF.
    Material: phi < 0; void (holes/outside): phi > 0
    """
    phi_beam = beam_sdf(x)
    if len(hole_centers) == 0:
        return phi_beam
    
    # Compute SDF to each hole (negative inside hole, positive outside)
    hole_terms = []
    for c, r in zip(hole_centers, hole_radii):
        hole_terms.append(circle_sdf(x, c, r))
    hole_terms = np.stack(hole_terms, axis=0)
    
    # Union of all holes: negative inside any hole
    phi_holes_union = np.min(hole_terms, axis=0)
    
    # Subtraction: max(phi_beam, -phi_holes_union)
    return np.maximum(phi_beam, -phi_holes_union)

def initialize_sdf_field(mesh, hole_centers, hole_radii):
    """
    Evaluate the combined SDF on mesh nodes (for FEM initialization).
    """
    coords = mesh.geometry.x  # (num_nodes, 2)
    return combined_sdf(coords, hole_centers, hole_radii)

def fixed_end(x):
    return np.isclose(x[0], cx-hx, atol=1e-8)

def construct_fem_system(u, v, phi, Delta, bcs: List[Any]):
    r"""Construct the FEM system for linear elasticity."""
    epsilon_u = strain(u)
    epsilon_v = strain(v)
    sigma_u = 2 * mu * epsilon_u + lmbda * ufl.tr(epsilon_u) * ufl.Identity(len(u))
    
    a = inner(sigma_u, epsilon_v) * heaviside_cubic(phi, Delta) * ufl.dx
    
    nom_grad_phi = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-12)
    delta_phi = dirac_delta_cubic_plus(phi, Delta)
    chi = load_domain(Delta)
    
    L = inner(f, v) * heaviside_cubic(phi, Delta) * ufl.dx \
        + chi * inner(traction, v) * delta_phi * nom_grad_phi * dx 
    return a, L 
    
def construct_adjoint_system(w, v, u, phi, Delta, bcs: List[Any]):
    r"""
    Solve the adjoint displacement field w.
    FIXED: Corrected bilinear form to be symmetric in w and v
    """
    nom_grad_phi = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8)
    delta_phi = dirac_delta_cubic_plus(phi, Delta)
    chi = load_domain(Delta)
    
    # FIX: Use symmetric form σ(w):ε(v)
    epsilon_w = strain(w)
    epsilon_v = strain(v)
    sigma_w = 2 * mu * epsilon_w + lmbda * ufl.tr(epsilon_w) * ufl.Identity(len(w))
    
    a_adj = inner(sigma_w, epsilon_v) * heaviside_cubic(phi, Delta) * ufl.dx
    L_adj = inner(f, v) * heaviside_cubic(phi, Delta) * ufl.dx \
        + chi * inner(traction, v) * delta_phi * nom_grad_phi * dx
    return a_adj, L_adj

def obj_strain_energy(mu, lmbda, phi, Delta, u, v):
    r"""Compute the strain energy objective function."""
    epsilon_u = strain(u)
    epsilon_v = strain(v)
    sigma_u = 2.0 * mu * epsilon_u + lmbda * div(u) * ufl.Identity(len(u)) 
    W = inner(sigma_u, epsilon_v) * heaviside_cubic(phi, Delta) * ufl.dx
    return W
    
def level_set_from_sdf(sdf:Function, phi_value=0.0, inverse=True):
    """Create an isosurface level set function from a signed distance function."""
    V = sdf.function_space
    if inverse:
        iso_expr = -sdf + phi_value 
    else:
        iso_expr = sdf - phi_value
    iso = fem.Function(V)
    iso.interpolate(fem.Expression(iso_expr, V.element.interpolation_points()))
    return iso 

def volume_fraction(domain: mesh.Mesh, phi: Function, Delta: float):
    r"""Compute the volume fraction of the material defined by the level set function."""
    volume_material = fem.assemble_scalar(fem.form(heaviside_cubic(phi, Delta) * ufl.dx))
    volume_all = fem.assemble_scalar(fem.form(1.0 * ufl.dx(domain)))
    return volume_material / volume_all

def compute_level_set_opt(
    V: FunctionSpace, 
    phi: Function, 
    Delta: float,
    u_sol: Function, 
    w_sol: Function,
    vol_target: float=0.5,
    protect_load_region: bool=True,
    stress_threshold: float=0.1):
    r"""
    Compute the sensitivity (beta) and velocity field for level set update.
    
    FIXED: 
    1. Corrected beta formula: σ(u):ε(w) instead of σ(u):ε(u)
    2. Added comprehensive load path protection
    3. Added stress-based protection for high-stress regions
    """
    V_n = ufl.TrialFunction(V)
    psi = TestFunction(V)
    
    grad_phi = ufl.grad(phi)
    nom_grad_phi = ufl.sqrt(inner(grad_phi, grad_phi) + 1e-8)
    
    # Correct sensitivity calculation
    epsilon_u = strain(u_sol)
    epsilon_w = strain(w_sol)
    sigma_u = 2 * mu * epsilon_u + lmbda * ufl.tr(epsilon_u) * ufl.Identity(len(u_sol))
    
    chi = load_domain(Delta)
    curvature = div(grad(phi)/nom_grad_phi)
    
    # CORRECTED FORMULA: β = F(u) + f·w - τ·w·κ - σ(u):ε(w)
    Fu = inner(sigma_u, epsilon_u)
    beta = Fu + inner(f, w_sol) - chi * inner(traction, w_sol) * curvature \
           - inner(sigma_u, epsilon_w)
    
    delta_phi = dirac_delta_cubic_plus(phi, Delta)
    
    # Lagrange multiplier calculation
    mu_lsm = fem.Constant(msh, 1.0)
    lmbda_lsm_num = assemble_scalar(fem.form(
        (1.0 / mu_lsm**2) * beta * delta_phi * nom_grad_phi * dx
    ))
    lmbda_lsm_den = assemble_scalar(fem.form(
        (1.0  / mu_lsm**2) * delta_phi * nom_grad_phi * dx
    ))
    lmbda_lsm = - lmbda_lsm_num / (lmbda_lsm_den + 1e-8)
    
    # Volume constraint
    vol_frac = volume_fraction(msh, phi, Delta)
    if vol_frac > vol_target + 1e-3:
        lmbda_lsm = max(0.0, lmbda_lsm)
    
    # Compute velocity field
    a_lsm = inner(mu_lsm**2 * V_n, psi) * dx
    L_lsm = -inner((beta + lmbda_lsm) * delta_phi, psi) * dx
    
    problem_v = LinearProblem(a_lsm, L_lsm, bcs=[])
    V_n_sol = problem_v.solve()
    
    # ENHANCED: Protect critical load paths
    if protect_load_region:
        # Protect load application area
        def in_load_region(x):
            return load_domain_expr(x, Delta=Delta)
        
        # Protect support area
        def in_support_region(x):
            return support_domain_expr(x)
        
        # Protect critical structural paths
        def in_critical_path(x):
            return critical_path_expr(x, Delta=Delta)
        
        load_dofs = fem.locate_dofs_geometrical(V, in_load_region)
        support_dofs = fem.locate_dofs_geometrical(V, in_support_region)
        critical_dofs = fem.locate_dofs_geometrical(V, in_critical_path)
        
        # Zero velocity in all protected regions
        all_protected = np.unique(np.concatenate([load_dofs, support_dofs, critical_dofs]))
        V_n_sol.x.array[all_protected] = 0.0
        
        # STRESS-BASED PROTECTION: Protect high-stress regions
        # Compute strain energy density at each node
        strain_energy_density = u_sol.x.array[::2]**2 + u_sol.x.array[1::2]**2  # Simplified
        max_sed = np.max(strain_energy_density) + 1e-12
        normalized_sed = strain_energy_density / max_sed
        
        # Find high-stress DOFs (top percentile)
        high_stress_mask = normalized_sed > stress_threshold
        high_stress_dofs = np.where(high_stress_mask)[0]
        
        # Reduce velocity in high-stress regions (they're load-carrying)
        V_n_sol.x.array[high_stress_dofs] *= 0.1  # Keep 90% of material
        
        # ADDITIONAL: Reduce velocity magnitude in nearby regions (gradual protection)
        def near_critical(x):
            near_bottom = np.abs(x[1] - (cy - hy)) < 5.0 * Delta
            near_load = x[0] > cx + hx - 0.3
            return np.logical_and(near_bottom, near_load).astype(np.float64)
        
        damping_dofs = fem.locate_dofs_geometrical(V, near_critical)
        V_n_sol.x.array[damping_dofs] *= 0.3  # Reduce velocity by 70%
    
    return V_n_sol

def update_level_set(
    phi0: Function,
    V_n: Function,
    w: float=0.0,
    g: fem.Function = None,
    fixed_dofs: List[int]=None,
    dt: float=1e-5) -> Function:
    r"""Update the level set function using Hamilton-Jacobi equation."""
    V = phi0.function_space
    phi_new = fem.Function(V)
    grad_phi_nom = ufl.sqrt(inner(grad(phi0), grad(phi0)) + 1e-8) 
    
    # Enforce V_n = 0 on fixed boundary
    if fixed_dofs is not None:
        V_n.x.array[fixed_dofs] = 0.0
    
    if g is None:
        g = fem.Function(V)
        g.x.array[:] = 0.0
    
    expr_update = phi0 + dt * (V_n * grad_phi_nom - w * g)
    phi_new.interpolate(fem.Expression(expr_update, V.element.interpolation_points()))
    return phi_new

def check_convergence(phi: Function, Delta, V_n, tol=1e-3):
    r"""Check convergence of the level set function update."""
    V_n_abs = ufl.sqrt(V_n ** 2)  
    nom_grad_phi = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8) 
    delta_phi = dirac_delta_cubic_plus(phi, Delta)
    rel_change_expr = V_n_abs * delta_phi * nom_grad_phi * dx
    Gamma = assemble_scalar(fem.form(rel_change_expr))
    return Gamma < tol 


def main():
    V_TARGET = 0.7
    iterations = 30
    
    # Boundary conditions
    fixed_dofs_v = fem.locate_dofs_geometrical(V, fixed_end)
    bc_fixed = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_dofs_v, V)
    bcs = [bc_fixed]
    
    # Initialize level set function
    sdf = fem.Function(V_phi)
    centers, radii = place_holes_grid(6, 2, radius=0.03, margin=0.075)
    sdf_values = initialize_sdf_field(msh, centers, radii)
    sdf.x.array[:] = sdf_values[:]
    phi = level_set_from_sdf(sdf, phi_value=0.0)
    
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)    
    w = ufl.TrialFunction(V)
    
    # Create output directory
    if not os.path.exists("./output"):
        os.mkdir("./output") 
    
    with io.XDMFFile(MPI.COMM_WORLD, f"./output/level_set_evolution_fixed.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        phi, _ = reinitialize_level_set(phi, nsteps=200, verbose=False)
        
        for iter in range(iterations):
            # Cell size for smoothing
            h = fem.Function(V_phi) 
            h_expr = ufl.CellDiameter(msh) 
            h.interpolate(fem.Expression(h_expr, V_phi.element.interpolation_points())) 
            h_min = np.min(h.x.array)
            Delta = 2.5 * h_min
            
            # Solve primal problem
            a, L = construct_fem_system(u, v, phi=phi, Delta=Delta, bcs=bcs)
            fem_problem = LinearProblem(a, L, bcs=bcs)
            u_sol = fem_problem.solve()
                        
            # Solve adjoint problem (FIXED)
            a_adj, L_adj = construct_adjoint_system(w, v, u_sol, phi, Delta=Delta, bcs=bcs) 
            fem_problem_adj = LinearProblem(a_adj, L_adj, bcs=bcs)
            w_sol = fem_problem_adj.solve()
            
            # Compute velocity field (FIXED with comprehensive protection)
            V_n = compute_level_set_opt(V_phi, phi, Delta, u_sol, w_sol, 
                                       vol_target=V_TARGET, 
                                       protect_load_region=True,
                                       stress_threshold=0.15)  # Protect top 15% stressed regions
            V_max = np.max(np.abs(V_n.x.array)) + 1e-8
            dt = h_min / (2.0 * V_max + 1e-8)
            
            # Write output
            phi.name = "level_set"
            u_sol.name = "displacement"
            w_sol.name = "adjoint_displacement"
            V_n.name = "level_set_velocity"
            xdmf.write_function(phi, t=iter)
            xdmf.write_function(u_sol, t=iter)
            xdmf.write_function(w_sol, t=iter)
            xdmf.write_function(V_n, t=iter)
            
            # Update level set (protect all critical regions)
            def protected_regions(x):
                load_region = load_domain_expr(x, Delta=Delta)
                support_region = support_domain_expr(x)
                critical = critical_path_expr(x, Delta=Delta)
                fixed = fixed_end(x)
                return np.logical_or.reduce([load_region, support_region, critical, fixed])
            
            fixed_dofs_phi = fem.locate_dofs_geometrical(V_phi, protected_regions)
            phi_new = update_level_set(phi, V_n, fixed_dofs=fixed_dofs_phi, dt=dt) 
            phi_new, _ = reinitialize_level_set(phi_new, nsteps=100, verbose=False)
            phi.x.array[:] = phi_new.x.array[:]
            
            # Compute objectives
            strain_energy = assemble_scalar(fem.form(
                obj_strain_energy(mu, lmbda, phi, Delta, u_sol, u_sol)
            ))
            vol_frac = volume_fraction(msh, phi, Delta)
            
            print(f"Iter: {iter}, V_max: {V_max:.4e}, dt: {dt:.4e}, "
                  f"Vol: {vol_frac:.4f}, Energy: {strain_energy:.4e}")
            
            if check_convergence(phi, Delta, V_n, tol=1e-3):
                print("Converged!")
                break
        
        # Write final state
        xdmf.write_function(phi, t=iterations)
        xdmf.write_function(u_sol, t=iterations)
        xdmf.write_function(w_sol, t=iterations)
        
                
if __name__ == "__main__": 
    main()