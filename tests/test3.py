import os
from pathlib import Path
from math import pi
import ufl
from ufl import (
    TrialFunction, TestFunction,
    grad, div, dx, inner, sqrt
)
from dolfinx import fem, mesh, io
from dolfinx.fem import (
    Function, assemble_scalar, form
)
from dolfinx.fem.petsc import LinearProblem
from typing import List, Any
from mpi4py import MPI
from petsc4py import PETSc
import numpy as np

# Change to script directory for output
os.chdir(Path(__file__).parent)

"""
Level Set Topology Optimization - Complete Implementation
Based on: "A Level Set Method for Structural Topology Optimization"

Theory:
1. Forward problem: solve for displacement u given level set φ
2. Adjoint problem: solve for adjoint displacement w
3. Sensitivity: compute β using u and w
4. Lagrange multiplier: λ enforces volume constraint
5. Velocity: solve for V_n that moves the boundary
6. Update: evolve φ using V_n
"""

# ============================================================================
# Material Properties
# ============================================================================
class MaterialProperty:
    """Linear elastic material properties."""
    def __init__(self, E=200e9, nu=0.3):
        self.E = E
        self.nu = nu
        self.mu = E / (2.0 * (1.0 + nu))  # Shear modulus
        self.lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))  # Lamé parameter

mat_prop = MaterialProperty(E=200e9, nu=0.3)
mu = mat_prop.mu
lmbda = mat_prop.lmbda

# ============================================================================
# Mesh and Boundary Conditions
# ============================================================================
# Create cantilever beam mesh: [0, 1] × [-0.15, 0.15]
msh = mesh.create_rectangle(
    MPI.COMM_WORLD, 
    [[0.0, -0.15], [1.0, 0.15]], 
    [80, 24],  # Refined mesh for better results
    cell_type=mesh.CellType.triangle
)
dx = ufl.Measure("dx", domain=msh)

# Forces
f = fem.Constant(msh, (0.0, 0.0))  # Body force (zero)
traction = fem.Constant(msh, (0.0, -1.0e6))  # Downward traction on right edge

# Function spaces
V_disp = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))  # Displacement
V_scalar = fem.functionspace(msh, ("Lagrange", 1))  # Level set

def boundary_load_region(x):
    """Load region: right edge, bottom face, x ∈ [0.9, 1.0]"""
    return np.logical_and(
        np.logical_and(x[0] >= 0.90, x[0] <= 1.0),
        np.isclose(x[1], -0.15, atol=1e-8)
    )

def fixed_end(x):
    """Fixed boundary: left edge x = 0"""
    return np.isclose(x[0], 0.0, atol=1e-8)

# Boundary facets for traction
tdim = msh.topology.dim
fdim = tdim - 1
msh.topology.create_connectivity(fdim, tdim)
boundary_facets = mesh.locate_entities_boundary(msh, fdim, boundary_load_region)
marked_values = np.full_like(boundary_facets, 1, dtype=np.int32)
facet_tag = mesh.meshtags(msh, fdim, boundary_facets, marked_values)
ds_load = ufl.Measure("ds", domain=msh, subdomain_data=facet_tag)

# Boundary conditions
fixed_dofs = fem.locate_dofs_geometrical(V_disp, fixed_end)
bc_fixed = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_dofs, V_disp)
bcs = [bc_fixed]

# ============================================================================
# Utility Functions
# ============================================================================
def strain(u):
    """Compute symmetric strain tensor ε(u) = 0.5(∇u + ∇u^T)"""
    return 0.5 * (ufl.grad(u) + ufl.grad(u).T)

def stress(u):
    """Compute stress tensor σ(u) = 2με(u) + λtr(ε(u))I"""
    eps = strain(u)
    return 2.0 * mu * eps + lmbda * ufl.tr(eps) * ufl.Identity(len(u))

def heaviside(phi, epsilon=0.05):
    """
    Smoothed Heaviside function.
    H(φ) = 1 if φ > ε
    H(φ) = 0 if φ < -ε
    H(φ) = 0.5(1 + φ/ε + sin(πφ/ε)/π) if |φ| ≤ ε
    """
    return ufl.conditional(
        ufl.gt(phi, epsilon), 1.0,
        ufl.conditional(
            ufl.lt(phi, -epsilon), 0.0,
            0.5 * (1.0 + phi/epsilon + ufl.sin(pi*phi/epsilon)/pi)
        )
    )

def dirac_delta(phi, epsilon=0.05):
    """
    Smoothed Dirac delta function (derivative of Heaviside).
    δ(φ) ≈ (1/2ε)(1 + cos(πφ/ε)) if |φ| ≤ ε, else 0
    """
    return ufl.conditional(
        ufl.gt(ufl.sqrt(phi**2), epsilon), 0.0,
        0.5 * (1.0 + ufl.cos(pi * phi / epsilon)) / epsilon
    )

def volume_fraction(phi: Function):
    """Compute volume fraction: V_f = ∫H(φ)dΩ / ∫dΩ"""
    vol = assemble_scalar(form(heaviside(phi) * dx))
    total_vol = assemble_scalar(form(1.0 * dx))
    return vol / total_vol

def beam_sdf(x):
    """TOP
    Signed distance function for rectangle [0, 1] × [-0.15, 0.15].
    Negative inside, positive outside.
    """
    cx, cy = 0.5, 0.0  # Center
    hx, hy = 0.5, 0.15  # Half-widths
    qx = np.abs(x[0] - cx) - hx
    qy = np.abs(x[1] - cy) - hy
    outside = np.sqrt(np.maximum(qx, 0.0)**2 + np.maximum(qy, 0.0)**2)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside

def initialize_phi_with_holes(V_scalar, hole_radius=0.03, num_holes_x=5, num_holes_y=3):
    """
    Initialize level set with a grid of holes.
    φ > 0 = material (H ≈ 1)
    φ < 0 = void (H ≈ 0)
    
    Start with material everywhere (φ > 0), then carve holes (φ < 0).
    """
    phi = Function(V_scalar)
    x_coords = V_scalar.tabulate_dof_coordinates()
    
    # Start with full material: φ = +constant inside beam, large positive outside
    # beam_sdf is negative inside beam, positive outside
    # We want: inside beam → φ > 0, outside beam → φ >> 0 (doesn't matter)
    phi_values = -beam_sdf(x_coords.T)  # Positive inside beam
    
    # Ensure all values inside beam are positive (material)
    # Set a baseline: φ = 0.1 inside beam initially
    phi_values = np.where(phi_values > 0, 0.1, -0.1)
    
    # Add holes in a grid pattern - make φ < 0 in holes (void)
    x_spacing = 0.8 / num_holes_x
    y_spacing = 0.24 / num_holes_y
    x_start = 0.15
    y_start = -0.12 + y_spacing/2
    
    for i in range(num_holes_x):
        for j in range(num_holes_y):
            cx = x_start + i * x_spacing
            cy = y_start + j * y_spacing
            dist = np.sqrt((x_coords[:, 0] - cx)**2 + (x_coords[:, 1] - cy)**2)
            # Inside hole: dist < hole_radius, set φ negative
            in_hole = dist < hole_radius * 1.5  # Slightly larger for smooth transition
            hole_phi = -(hole_radius - dist)  # Negative inside, positive outside
            phi_values = np.where(in_hole, np.minimum(phi_values, hole_phi), phi_values)
    
    phi.x.array[:] = phi_values
    return phi

# ============================================================================
# FEM Systems
# ============================================================================
def solve_forward_problem(phi: Function, bcs: List[Any]):
    """
    Solve forward elasticity problem: find u such that
    ∫σ(u):ε(v)H(φ)dΩ = ∫f·vH(φ)dΩ + ∫τ·vδ(φ)|∇φ|ds
    
    Returns: displacement field u
    """
    u = TrialFunction(V_disp)
    v = TestFunction(V_disp)
    
    # Left side: stiffness with Heaviside
    a = inner(stress(u), strain(v)) * heaviside(phi) * dx
    
    # Right side: body force + traction on load boundary
    # Traction is already on the boundary (ds), no need for Dirac delta!
    L = (inner(f, v) * heaviside(phi) * dx + 
         inner(traction, v) * ds_load(1))
    
    problem = LinearProblem(
        a, L, bcs=bcs,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
    )
    u_sol = problem.solve()
    return u_sol

def solve_adjoint_problem(u: Function, phi: Function, bcs: List[Any]):
    """
    Solve adjoint problem: find w such that
    ∫σ(v):ε(w)H(φ)dΩ = ∫σ(u):ε(v)H(φ)dΩ  (compliance minimization)
    
    This is equation (1.2.5): a(v,w,φ) = <J_u, v>
    
    Returns: adjoint displacement field w
    """
    w = TrialFunction(V_disp)
    v = TestFunction(V_disp)
    
    # Left side: a(v, w, φ) - note v is test, w is trial
    a_adj = inner(stress(v), strain(w)) * heaviside(phi) * dx
    
    # Right side: <J_u, v> = ∫σ(u):ε(v)H(φ)dΩ
    L_adj = inner(stress(u), strain(v)) * heaviside(phi) * dx
    
    # w = 0 on fixed boundary
    problem_adj = LinearProblem(
        a_adj, L_adj, bcs=bcs,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
    )
    w_sol = problem_adj.solve()
    return w_sol

def compute_sensitivity_beta(u: Function, w: Function, phi: Function):
    """
    Compute shape sensitivity β (equation 1.2.7):
    For compliance minimization: β = F(u) - W(u,w)
    
    where:
    - F(u) = 0.5*σ(u):ε(u) is strain energy density
    - W(u,w) = σ(u):ε(w) is the mixed term
    
    Returns: sensitivity expression β
    """
    # F(u) = 0.5 * σ(u):ε(u) - strain energy density
    F_u = 0.5 * inner(stress(u), strain(u))
    
    # W(u,w) = σ(u):ε(w)
    W_uw = inner(stress(u), strain(w))
    
    # β = F - W (body force f is zero in this problem)
    beta = F_u - W_uw
    
    return beta

def compute_lagrange_multiplier(beta, phi: Function, mu_lsm=1.0):
    """
    Compute Lagrange multiplier λ (equation 1.2.8):
    λ = -∫μ⁻²βδ(φ)|∇φ|dΩ / ∫μ⁻²δ(φ)|∇φ|dΩ
    
    Returns: scalar λ
    """
    grad_phi_norm = sqrt(inner(grad(phi), grad(phi)) + 1e-8)
    delta = dirac_delta(phi)
    
    numerator = assemble_scalar(
        form((1.0 / mu_lsm**2) * beta * delta * grad_phi_norm * dx)
    )
    denominator = assemble_scalar(
        form((1.0 / mu_lsm**2) * delta * grad_phi_norm * dx)
    )
    
    if abs(denominator) > 1e-12:
        lmbda = -float(numerator) / float(denominator)
    else:
        lmbda = 0.0
        
    return lmbda

def solve_velocity_field(beta, phi: Function, lmbda: float, mu_lsm=1.0):
    """
    Solve for velocity field V_n (equation 1.2.6):
    ∫μ²V_n·ψdΩ = -∫(β+λ₊)δ(φ)ψdΩ
    
    CRITICAL: Project beta to function space using L2 projection
    
    Returns: velocity field V_n
    """
    # L2 project beta to scalar function space
    beta_trial = TrialFunction(V_scalar)
    psi_test = TestFunction(V_scalar)
    a_proj = beta_trial * psi_test * dx
    L_proj = beta * psi_test * dx
    beta_func = Function(V_scalar)
    problem_proj = LinearProblem(a_proj, L_proj, bcs=[])
    beta_func = problem_proj.solve()
    
    # Now solve for velocity
    V_n = TrialFunction(V_scalar)
    psi = TestFunction(V_scalar)
    
    lmbda_plus = max(lmbda, 0.0)
    
    # Left side: ∫μ²V_n·ψdΩ
    a_vel = (mu_lsm**2) * V_n * psi * dx
    
    # Right side: -∫(β_func+λ₊)δ(φ)ψdΩ
    delta = dirac_delta(phi)
    L_vel = -(beta_func + lmbda_plus) * delta * psi * dx
    
    problem_vel = LinearProblem(
        a_vel, L_vel, bcs=[],
        petsc_options={"ksp_type": "cg", "pc_type": "hypre"}
    )
    V_n_sol = problem_vel.solve()
    
    return V_n_sol

def update_level_set(phi: Function, V_n: Function, dt: float):
    """
    Update level set using velocity field (equation 1.2.11):
    ∂φ/∂t = V_n|∇φ|
    
    Discretized as: φ^(n+1) = φ^n + dt·V_n·|∇φ^n|
    
    Returns: updated level set φ^(n+1)
    """
    phi_new = TrialFunction(V_scalar)
    psi = TestFunction(V_scalar)
    
    grad_phi_norm = sqrt(inner(grad(phi), grad(phi)) + 1e-8)
    
    # φ^(n+1) = φ^n + dt·V_n·|∇φ|
    a_update = phi_new * psi * dx
    L_update = (phi + dt * V_n * grad_phi_norm) * psi * dx
    
    problem = LinearProblem(a_update, L_update, bcs=[])
    phi_updated = problem.solve()
    
    return phi_updated

# ============================================================================
# Main Optimization Loop
# ============================================================================
def topology_optimization(
    phi_init: Function,
    max_iter: int = 100,
    dt: float = 0.01,
    tolerance: float = 1e-5,
    mu_lsm: float = 1.0
):
    """
    Main level set topology optimization algorithm.
    
    Args:
        phi_init: Initial level set function
        max_iter: Maximum iterations
        dt: Time step for level set update
        tolerance: Convergence tolerance on velocity norm
        mu_lsm: Regularization parameter (usually 1.0)
    
    Returns:
        Optimized level set and convergence history
    """
    phi = phi_init.copy()
    
    history = {
        'iteration': [],
        'objective': [],
        'volume_fraction': [],
        'velocity_norm': [],
        'lambda': []
    }
    
    print("="*70)
    print("LEVEL SET TOPOLOGY OPTIMIZATION")
    print("="*70)
    print(f"Initial volume fraction: {volume_fraction(phi):.4f}")
    print()
    
    for iteration in range(max_iter):
        print(f"--- Iteration {iteration} ---")
        
        # Step 1: Solve forward problem for displacement u
        u = solve_forward_problem(phi, bcs)
        
        # Step 2: Compute objective (compliance = strain energy for linear elasticity)
        objective = assemble_scalar(
            form(0.5 * inner(stress(u), strain(u)) * heaviside(phi) * dx)
        )
        
        # Step 3: Compute volume fraction
        vf = volume_fraction(phi)
        
        # Step 4: Solve adjoint problem for w
        w = solve_adjoint_problem(u, phi, bcs)
        
        # Step 5: Compute sensitivity β
        beta = compute_sensitivity_beta(u, w, phi)
        
        # Step 6: Compute Lagrange multiplier λ
        lmbda = compute_lagrange_multiplier(beta, phi, mu_lsm)
        
        # Step 7: Solve for velocity field V_n
        V_n = solve_velocity_field(beta, phi, lmbda, mu_lsm)
        
        # Step 8: Compute velocity norm for convergence
        vel_norm = np.sqrt(assemble_scalar(form(V_n**2 * dx)))
        
        # Store history
        history['iteration'].append(iteration)
        history['objective'].append(float(objective))
        history['volume_fraction'].append(float(vf))
        history['velocity_norm'].append(float(vel_norm))
        history['lambda'].append(float(lmbda))
        
        # Print progress
        print(f"  Objective (J):      {objective:.6e}")
        print(f"  Volume fraction:    {vf:.4f}")
        print(f"  Velocity norm:      {vel_norm:.6e}")
        print(f"  Lambda:             {lmbda:.6e}")
        
        # Check convergence
        if vel_norm < tolerance:
            print(f"\n✓ Converged at iteration {iteration}!")
            break
        
        # Step 9: Update level set with adaptive time stepping
        adaptive_dt = min(dt, 0.5 / max(vel_norm, 1e-6))
        phi = update_level_set(phi, V_n, adaptive_dt)
        print(f"  Time step used:     {adaptive_dt:.6e}")
        print()
    
    print("="*70)
    print("OPTIMIZATION COMPLETE")
    print("="*70)
    print(f"Final objective:        {history['objective'][-1]:.6e}")
    print(f"Final volume fraction:  {history['volume_fraction'][-1]:.4f}")
    print(f"Total iterations:       {len(history['iteration'])}")
    
    return phi, history

# ============================================================================
# Main Execution
# ============================================================================
if __name__ == "__main__":
    # Initialize level set with holes
    print("Initializing level set function...")
    phi_initial = initialize_phi_with_holes(
        V_scalar, 
        hole_radius=0.025,
        num_holes_x=6,
        num_holes_y=3
    )
    
    # Save initial design
    with io.XDMFFile(msh.comm, "initial_phi.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(phi_initial)
    print("✓ Saved initial design to 'initial_phi.xdmf'")
    
    # Run optimization
    phi_optimized, history = topology_optimization(
        phi_initial,
        max_iter=50,
        dt=0.005,  # Smaller time step for stability
        tolerance=1e-4,  # Less strict tolerance
        mu_lsm=0.1  # Smaller regularization
    )
    
    # Save optimized design
    with io.XDMFFile(msh.comm, "optimized_phi.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(phi_optimized)
    print("✓ Saved optimized design to 'optimized_phi.xdmf'")
    
    # Save convergence history
    import json
    with open("convergence_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("✓ Saved convergence history to 'convergence_history.json'")
    
    print("\nDone! View results in ParaView using the .xdmf files.")
