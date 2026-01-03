from math import e
from ufl import (
    FunctionSpace, TrialFunction, TestFunction,
    grad, div, dx, inner, conditional, lt, gt, Constant, atan, pi,
)
import ufl
from dolfinx import fem, mesh 
from dolfinx.fem import (
    FunctionSpace, Function, assemble_scalar, 
    )
from dolfinx.fem.petsc import (assemble_matrix, LinearProblem)
from typing import List, Any
from cellgen.core.material import MaterialProperty
from cellgen.core.mechanical import mises_stress, strain, strain_energy, stress
from cellgen.plot.save_files import save_function_to_file
from cellgen.utils.utils_functions import (heaviside, dirac_delta)
from mpi4py import MPI
from petsc4py import PETSc 
import numpy as np
import os

os.chdir(os.path.dirname(__file__)) 

"""
Level set Topology optimization with STABLE volume constraint:
- Separate volume sensitivity term (not mixed into Lagrange multiplier)
- Conservative penalty weight
- Projected gradient approach for constraint enforcement
"""

mat_prop = MaterialProperty(E=200e9, nu=0.3)
mu, lmbda = mat_prop.mu, mat_prop.lmbda

cx, cy = 0.5, 0.0
hx, hy = 0.5, 0.15

# Create mesh
msh = mesh.create_rectangle(MPI.COMM_WORLD, [[cx-hx, cy-hy], [cx + hx, cy + hy]], [50, 15])
f = fem.Constant(msh, (0.0, 0.0)) # body force  
transaction = fem.Constant(msh, (0.0, -1.5e6)) # traction force  

# TARGET VOLUME FRACTION
TARGET_VOLUME_FRACTION = 0.5  # Keep 50% of material


def beam_sdf(x):
    """True signed distance function for the rectangle."""
    qx = np.abs(x[0] - cx) - hx
    qy = np.abs(x[1] - cy) - hy
    outside = np.sqrt(np.maximum(qx, 0.0)**2 + np.maximum(qy, 0.0)**2)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside

def boundary_load_region(x):
    """Load region on bottom face at right edge."""
    return np.logical_and(
        np.logical_and(x[0] >= 0.0, x[0] <= 1.0),
        np.isclose(x[1], cy-hy, atol=1e-8)
    )
    
def fixed_end(x):
    return np.isclose(x[0], cx-hx, atol=1e-8)

# Locate boundary facets for load application
tdim = msh.topology.dim
fdim = tdim - 1
msh.topology.create_connectivity(fdim, tdim)

boundary_facets = mesh.locate_entities_boundary(msh, fdim, boundary_load_region)
marked_values = np.full_like(boundary_facets, 1, dtype=np.int32)
facet_tag = mesh.meshtags(msh, fdim, boundary_facets, marked_values)

# Create custom measure for load boundary
ds_load = ufl.Measure("ds", domain=msh, subdomain_data=facet_tag)


def construct_fem_system(u, v, phi, h_param, bcs: List[Any]):
    epsilon_u = strain(u)
    epsilon_v = strain(v)
    sigma_u = 2 * mu * epsilon_u + lmbda * ufl.tr(epsilon_u) * ufl.Identity(len(u)) 
    
    grad_phi_nom = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8)
    
    a = inner(sigma_u, epsilon_v) * heaviside(phi, h_param) * ufl.dx
    L = inner(f, v) * heaviside(phi, h_param) * ufl.dx + inner(transaction, v) * dirac_delta(phi, h_param) * grad_phi_nom * ds_load(1)
    return a, L

def construct_adjoint_system(w, v, u, phi, h_param, bcs: List[Any]):
    a_adj = obj_strain_energy_density(mu, lmbda, phi, v, w, h_param) * ufl.dx
    L_adj = obj_strain_energy_density(mu, lmbda, phi, u, v, h_param) * ufl.dx
    return a_adj, L_adj

#region "Helper functions"
def obj_strain_energy(mu, lmbda, phi: Function, u: Function, h_param: float):
    epsilon_u = strain(u)
    sigma_u = 2.0 * mu * epsilon_u + lmbda * div(u) * ufl.Identity(len(u)) 
    W = 0.5 * inner(sigma_u, epsilon_u) * heaviside(phi, h_param) * ufl.dx
    return W

def obj_strain_energy_density(mu, lmbda, phi, u, v, h_param):
    sigma_u = stress(mu, lmbda, u)
    epsilon_v = strain(v)
    F = inner(sigma_u, epsilon_v) * heaviside(phi, h_param)
    return F

def control_fun_from_sdf(sdf: Function, phi_value=0.0):
    V = sdf.function_space
    iso_expr = -sdf + phi_value 
    iso = fem.Function(V) 
    iso.interpolate(fem.Expression(iso_expr, V.element.interpolation_points()))
    return iso 

def volume_fraction(domain: mesh.Mesh, phi: Function, h_param: float):
    volume_material = fem.assemble_scalar(fem.form(heaviside(phi, h_param) * ufl.dx))
    volume_all = fem.assemble_scalar(fem.form(1.0 * ufl.dx(domain)))
    return volume_material / volume_all

def compute_level_set_opt(V: FunctionSpace, phi: Function, u_sol: Function, w_sol: Function, 
                          h_param: float, lagrange_multiplier: float):
    r"""
    Compute velocity field with SEPARATED volume constraint.
    
    The velocity is computed as:
    V_n = -μ^(-2) * (β_compliance + λ_volume)
    
    where:
    - β_compliance = shape sensitivity for compliance
    - λ_volume = separate Lagrange multiplier for volume (passed in)
    """
    V_n = ufl.TrialFunction(V)
    psi = TestFunction(V)
    
    F = obj_strain_energy_density(mu, lmbda, phi, u_sol, u_sol, h_param)
    W = obj_strain_energy_density(mu, lmbda, phi, u_sol, w_sol, h_param) 
    
    abs_grad_phi = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8) 
    curvature = div(grad(phi)/abs_grad_phi) 
    
    # Compliance sensitivity
    beta_compliance = F - W + inner(f, w_sol) - inner(transaction, w_sol) * curvature 
    
    # Volume sensitivity (always 1 on the boundary)
    beta_volume = 1.0
    
    # Combined sensitivity with EXTERNAL Lagrange multiplier
    beta_total = beta_compliance + lagrange_multiplier * beta_volume
    
    mu_lsm = fem.Constant(msh, 1.0) 
    
    # Velocity field update
    a_lsm = inner(mu_lsm **2 * V_n, psi) * dx
    L_lsm = -inner(beta_total * dirac_delta(phi, h_param), psi) * dx
    
    # ONLY constrain V_n on fixed boundary
    bc_dofs = fem.locate_dofs_geometrical(V, fixed_end)  
    bc = fem.dirichletbc(fem.Constant(msh, 0.0), bc_dofs, V)
    
    problem_v = LinearProblem(a_lsm, L_lsm, bcs=[bc])
    V_n = problem_v.solve()
    
    return V_n
    
def update_level_set(phi0: Function, V_n: Function, dt: float):
    V = phi0.function_space
    phi_new = fem.Function(V)
    grad_phi_nom = ufl.sqrt(inner(grad(phi0), grad(phi0)) + 1e-8) 
    expr_update = phi0 + dt * V_n * grad_phi_nom  
    phi_new.interpolate(fem.Expression(expr_update, V.element.interpolation_points()))
    return phi_new

def reinitialize_level_set(phi: Function, dt_reinit: float, num_steps: int = 5):
    r"""Reinitialize to maintain |∇φ| ≈ 1."""
    V = phi.function_space
    phi0 = fem.Function(V)
    phi0.x.array[:] = phi.x.array[:]
    
    for step in range(num_steps):
        grad_phi_mag = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8)
        sign_phi0 = phi0 / ufl.sqrt(phi0**2 + 1e-6)
        update_expr = phi - dt_reinit * sign_phi0 * (grad_phi_mag - 1.0)
        
        phi_temp = fem.Function(V)
        phi_temp.interpolate(fem.Expression(update_expr, V.element.interpolation_points()))
        phi.x.array[:] = phi_temp.x.array[:]

def check_convergence(phi: Function, V_n: Function, h_param: float, tol=1e-3):
    V_n_abs = ufl.sqrt(V_n ** 2)  
    grad_phi_nom = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8) 
    rel_change_expr = V_n_abs * dirac_delta(phi, h_param) * grad_phi_nom * ufl.dx
    Gamma = assemble_scalar(fem.form(rel_change_expr))
    return Gamma < tol 
#endregion 

def main():
    # Function spaces
    V = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim, )))
    V_phi = fem.functionspace(msh, ("Lagrange", 1)) 
    
    fixed_dofs = fem.locate_dofs_geometrical(V, fixed_end) 
    bc_fixed = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_dofs, V)
    bcs = [bc_fixed]
    
    # Get mesh size
    h = fem.Function(V_phi) 
    h_expr = ufl.CellDiameter(msh) 
    h.interpolate(fem.Expression(h_expr, V_phi.element.interpolation_points())) 
    h_min = np.min(h.x.array)
    
    # Set smoothing parameter
    h_param = 2.0 * h_min
    print(f"Mesh h_min = {h_min:.6f}, smoothing = {h_param:.6f}")
    print(f"Target volume = {TARGET_VOLUME_FRACTION}")
    
    # Initialize level set
    sdf = fem.Function(V_phi)
    sdf.interpolate(lambda x: beam_sdf(x))
    phi = control_fun_from_sdf(sdf, phi_value=0.0)
    
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    w = ufl.TrialFunction(V)
    
    # Lagrange multiplier for volume constraint (updated via gradient ascent)
    lagrange_vol = 0.0
    learning_rate = 1e3  # Conservative learning rate for λ update
    
    for iter in range(100):
        # Solve state problem
        a, L = construct_fem_system(u, v, phi=phi, h_param=h_param, bcs=bcs)
        fem_problem = LinearProblem(a, L, bcs=bcs)
        u_sol = fem_problem.solve()
        
        # Solve adjoint problem
        a_adj, L_adj = construct_adjoint_system(w, v, u_sol, phi, h_param, bcs=bcs) 
        fem_problem_adj = LinearProblem(a_adj, L_adj, bcs=bcs)
        w_sol = fem_problem_adj.solve()
        
        # Current volume
        vol_frac = volume_fraction(msh, phi, h_param)
        volume_error = vol_frac - TARGET_VOLUME_FRACTION
        
        # Update Lagrange multiplier via gradient ascent
        # λ^{k+1} = λ^k + α * (V_current - V_target)
        lagrange_vol += learning_rate * volume_error
        
        # Clamp to prevent explosion
        lagrange_vol = np.clip(lagrange_vol, -1e6, 1e6)
        
        # Compute velocity with current λ
        V_n = compute_level_set_opt(V_phi, phi, u_sol, w_sol, h_param, lagrange_vol)
        
        # CFL condition
        V_max = np.max(np.abs(V_n.x.array)) + 1e-8
        dt_cfl = h_min / (V_max * 3.0)
        
        # Additional damping when far from volume target
        if abs(volume_error) > 0.1:  # If more than 10% off
            dt_cfl *= 0.5  # Extra conservative
        
        dt = dt_cfl
        
        # Update level set
        phi_new = update_level_set(phi, V_n, dt=dt) 
        phi.x.array[:] = phi_new.x.array[:]
        
        # Reinitialize every 5 iterations
        if (iter + 1) % 5 == 0:
            print(f"  -> Reinitializing at iter {iter}")
            reinitialize_level_set(phi, dt_reinit=0.1 * h_min, num_steps=5)
        
        # Metrics
        strain_energy = assemble_scalar(fem.form(obj_strain_energy(mu, lmbda, phi, u_sol, h_param))) 
        
        # Save
        save_function_to_file(phi, f"./output/level_set_iter_{iter}.xdmf")
        
        volume_err_pct = abs(volume_error) * 100
        print(f"Iter {iter:3d}: dt={dt:.6f}, Vol={vol_frac:.4f} (err={volume_err_pct:.1f}%), "
              f"Energy={strain_energy:.2e}, λ_vol={lagrange_vol:.2e}, V_max={V_max:.2e}")
        
        # Check convergence
        if check_convergence(phi, V_n, h_param, tol=5e-4) and volume_err_pct < 2.0:
            print("Converged!")
            break
    
if __name__ == "__main__": 
    main()