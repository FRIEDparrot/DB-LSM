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
Level set Topology optimization solver 
"""

E = 200e9
mat_prop = MaterialProperty(E=E, nu=0.3)
mu, lmbda = mat_prop.mu, mat_prop.lmbda
E_min = 1e-6  # minimum Young's modulus for void region 

cx, cy = 0.25, 0.0
hx, hy = 0.25, 0.15
elx, ely = 70, 40

# Create mesh
msh = mesh.create_rectangle(MPI.COMM_WORLD, [[cx-hx, cy-hy], [cx + hx, cy + hy]], [elx, ely])
f = fem.Constant(msh, (0.0, 0.0)) # body force = density * gravity  
traction = fem.Constant(msh, (0.0, -1.5e6)) # transaction force  1.5e6
# Locate boundary facets for load application
tdim = msh.topology.dim
fdim = tdim - 1
msh.topology.create_connectivity(fdim, tdim)
V = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim, ))) # function space for U 
V_phi = fem.functionspace(msh, ("Lagrange", 1))  # function space for level set phi and V_n 

def load_domain_expr(x, Delta):
    x_at_range = np.logical_and(x[0] >= 0.4, x[0] <= 0.5)
    y_at_range = np.isclose(x[1], cy - hy, atol=Delta)
    in_region = np.logical_and(x_at_range, y_at_range)
    return in_region.astype(np.float64) 

def load_domain(Delta):
    chi = fem.Function(V_phi) 
    def chi_expr(x):
        x_at_range = np.logical_and(x[0] >= 0.4, x[0] <= 0.5)
        y_at_range = np.isclose(x[1], cy - hy, atol=Delta)
        in_region = np.logical_and(x_at_range, y_at_range)
        return in_region.astype(np.float64)
    chi.interpolate(chi_expr)
    return chi

def fixed_end(x):
    return np.isclose(x[0], cx-hx, atol=1e-8)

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

def place_holes_by_spacing(target_spacing, radius=None, margin=0.05):
    """
    Place holes on a grid derived from a desired spacing (roughly 1/√density).
    - target_spacing: approximate center-to-center distance.
    - radius: if None, set to 40% of spacing/2.
    """
    width = 2 * hx - 2 * margin
    height = 2 * hy - 2 * margin
    x_holes = max(1, int(np.floor(width / target_spacing)))
    y_holes = max(1, int(np.floor(height / target_spacing)))
    return place_holes_grid(x_holes, y_holes, radius=radius, margin=margin)

def combined_sdf(x, hole_centers, hole_radii) -> np.ndarray:
    r"""
    Combine beam and holes into a single SDF.
    Material: phi < 0; void (holes/outside): phi > 0
    
    The SDF represents: beam \ holes (set subtraction)
    - Inside beam and outside all holes: negative (material)
    - Inside any hole or outside beam: positive (void)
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
    # This gives negative where inside beam AND outside all holes
    return np.maximum(phi_beam, -phi_holes_union)

def initialize_sdf_field(mesh, hole_centers, hole_radii):
    """
    Evaluate the combined SDF on mesh nodes (for FEM initialization).
    """
    coords = mesh.geometry.x  # (num_nodes, 2)
    return combined_sdf(coords, hole_centers, hole_radii)

def construct_fem_system(u, v, phi, Delta, bcs: List[Any]):
    r"""Construct the FEM system for linear elasticity.
    
    ..math :: 
        a(u, v , phi) = L(v, phi) 
        \sigma (u) : \epsilon(v) * H(\Phi(x)) d\Omega = \int_{\Omega} f \cdot v d\Omega + \int_{\Gamma_N} t \cdot v 
    """
    E_ratio = E_min + heaviside_cubic(phi, Delta) * (1.0 - E_min)
    mu_eff = E_ratio * mu 
    lmbda_eff = E_ratio * lmbda
    
    epsilon_u = strain(u)
    epsilon_v = strain(v)
    sigma_u = 2 * mu_eff * epsilon_u + lmbda_eff * ufl.tr(epsilon_u) * ufl.Identity(len(u))
    
    # a should have no 0.5 coefficient 
    a = inner(sigma_u, epsilon_v) * heaviside_cubic(phi, Delta) * ufl.dx
    
    nom_grad_phi = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-12)
    delta_phi = dirac_delta_cubic_plus(phi, Delta)
    chi = load_domain(Delta)
    # We can use integration over delta function instead of boundary integral
    L = inner(f, v) * heaviside_cubic(phi, Delta) * ufl.dx \
        + chi * inner(traction, v) * delta_phi * nom_grad_phi * dx 
    return a, L 

def construct_adjoint_system(w, v, u, phi, Delta, bcs: List[Any]):
    r"""
    Solve the adjoint displacement field w.
    
    ..math :: 
        a(v, w, phi) = <J_u(u, phi), v>  
        a = \int_{\Omega} \sigma(v) : 1/2 * \epsilon(w) * H(\Phi(x)) d\Omega 
        L = \int_{\Omega} f \cdot v * H(\Phi(x)) d\Omega + \int_{\Gamma_N} t \cdot v * H(\Phi(x)) d\Gamma_N 
        
    Note : 
        J_u = \int  \sigma : epsilon(v) * H(\Phi(x)) d\Omega 
    """
    nom_grad_phi = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8)
    delta_phi = dirac_delta_cubic_plus(phi, Delta)
    chi = load_domain(Delta)
    
    E_ratio = E_min + heaviside_cubic(phi, Delta) * (1.0 - E_min)
    mu_eff = E_ratio * mu
    lmbda_eff = E_ratio * lmbda
    
    epsilon_v = strain(v)
    epsilon_w = strain(w)
    sigma_v = 2.0 * mu_eff * epsilon_v + lmbda_eff * div(v) * ufl.Identity(len(v)) 
    
    a_adj = inner(sigma_v, epsilon_w) * heaviside_cubic(phi, Delta) * ufl.dx
    L_adj = inner(f, v) * heaviside_cubic(phi, Delta) * ufl.dx \
        + chi * inner(traction, v) * delta_phi * nom_grad_phi * dx
    return a_adj, L_adj

def level_set_from_sdf(sdf:Function, phi_value=0.0, inverse=True):
    """
    Create an isosurface level set function from a signed distance function.

    :param sdf: Signed distance function.
    :param iso_value: Isovalue for the level set.
    :return: Level set function. (ufl expression)
    """
    V = sdf.function_space
    if inverse:
        iso_expr = -sdf + phi_value 
    else:
        iso_expr = sdf - phi_value
    iso = fem.Function(V)
    iso.interpolate(fem.Expression(iso_expr, V.element.interpolation_points()))
    return iso 

def volume_fraction(domain: mesh.Mesh, phi: Function, Delta: float):
    r"""
    Compute the volume fraction of the material defined by the level set function.

    :param iso: Level set function.
    
    ..math ::
        V_f = \frac{\int_{\Omega} H(\Phi(x)) d\Omega   
    
    :return: Volume fraction.
    """
    volume_material = fem.assemble_scalar(fem.form(heaviside_cubic(phi, Delta) * ufl.dx))
    volume_all = fem.assemble_scalar(fem.form(1.0 * ufl.dx(domain)))
    return volume_material / volume_all

def compute_effective_stress(u_sol: Function, phi: Function, Delta: float):
    r"""
    Compute the effective stress tensor as an interpolated function.
    
    :param u_sol: Displacement solution.
    :param phi: Level set function.
    :param Delta: Smoothing parameter.
    :return: Stress tensor as a tensor function.
    """
    E_ratio = E_min + heaviside_cubic(phi, Delta) * (1.0 - E_min)
    mu_eff = E_ratio * mu
    lmbda_eff = E_ratio * lmbda
    
    epsilon_u = strain(u_sol)
    sigma_u = 2 * mu_eff * epsilon_u + lmbda_eff * ufl.tr(epsilon_u) * ufl.Identity(len(u_sol))
    
    return sigma_u

def compute_level_set_opt(
    V: FunctionSpace, 
    phi: Function, 
    Delta: float,
    u_sol: Function,
    w_sol: Function,
    fixed_dofs:List[int]=None,
    penalty = 1e2,
    vol_target: float=0.5):
    r"""
    Compute the sensitivity (beta) of the objective function with respect to the level set.
    
    ..math :: 
        \mathcal{L} = J - a + L
        \beta (u, w, \Phi ) = f \cdot  u + p w - \tau w \kappa - \sigma (u): \varepsilon (u)
    
    :param V: Function space for velocity field.
    :param phi: Level set function.
    :param u_sol: Displacement solution.
    :param w_sol: Adjoint displacement solution.
    :return: Velocity field for level set update. 
    """
    # V must be 2D/3D vector function space
    V_n = ufl.TrialFunction(V)  # scalar function V_n on every isoline Psi  
    psi = TestFunction(V)
    
    # **no Phi the first term, J has d\Phi** 
    grad_phi = ufl.grad(phi)
    nom_grad_phi = ufl.sqrt(inner(grad_phi, grad_phi) + 1e-8)
    
    # compute sensitivity beta using interpolated stress
    epsilon_u = strain(u_sol)
    sigma_u = compute_effective_stress(u_sol, phi, Delta)
    
    # Maximize Stiffness (Minimize Strain energy)
    beta = -inner(sigma_u, epsilon_u)  # boundary sensitivity only
    
    nom_grad_phi = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8)
    delta_phi = dirac_delta_cubic_plus(phi, Delta)
    
    # numerator of lmbda
    mu_lsm = fem.Constant(msh, 1.0)   # more regularization for level set method
    lmbda_lsm_num = assemble_scalar(fem.form(
        (1.0 / mu_lsm**2) * beta * delta_phi * nom_grad_phi * dx
    ))
    # denominator of lmbda
    lmbda_lsm_den = assemble_scalar(fem.form(
        (1.0  / mu_lsm**2) * delta_phi * nom_grad_phi * dx
    ))
    lmbda_lsm = -lmbda_lsm_num / (lmbda_lsm_den + 1e-8)  # calculate lmbda 
    
    # apply volume constraint only when active (**PENAL LAMBDA**)
    vol_frac = volume_fraction(msh, phi, Delta)  
    lmbda_lsm += penalty * (vol_frac - vol_target) 
    if vol_frac <= vol_target + 1e-3:
        lmbda_lsm = 0.0  # add material only when below target volume fraction 
    
    # compute the LSM update function for Velocity field  
    a_lsm = inner(mu_lsm**2 * V_n, psi) * dx
    L_lsm = - inner((beta  + lmbda_lsm) * dirac_delta_cubic_plus(phi, Delta), psi) * dx
    bc = fem.dirichletbc(0.0, fixed_dofs, V)
    
    # for V_n there are no boundary condition (hold for any function psi) 
    problem_v = LinearProblem(a_lsm, L_lsm, bcs=[bc])
    V_n = problem_v.solve()
    return V_n

def update_level_set(
    phi0: Function,
    V_n: Function,
    w: float=0.0,
    g: fem.Function = None,
    fixed_dofs: List[int]=None,
    dt: float=1e-5) -> Function:
    r"""
    Spread the velocity field defined on the level set to the entire domain.
    This function solves the Hamilton-Jacobi equation for level set update.
    
    .. math::
        \frac{ \partial \Phi }{ \partial t } = V_{n}(x) \left| \nabla \Phi \right| - w g(x)
        
    boundary conditions:
        V_n(x) = 0 on fixed dofs. 
    
    :param phi0: Initial level set function.
    :param V_n: Velocity field on the level set.
    :param dofs_fixed: Fixed degrees of freedom. 
    :param dt: Time step.
    :return: Updated level set function.
    """
    V = phi0.function_space
    phi_new = fem.Function(V)
    grad_phi_nom = ufl.sqrt(inner(grad(phi0), grad(phi0)) + 1e-8) 
    
    # enforce the V_n = 0 on fixed boundary
    if fixed_dofs is not None:
        V_n.x.array[fixed_dofs] = 0.0
    
    if g is None:
        g = fem.Function(V)
        g.x.array[:] = 0.0
    
    expr_update = phi0 + dt * (V_n * grad_phi_nom - w * g)
    # evalutate the expresssion and write to a new function
    phi_new.interpolate(fem.Expression(expr_update, V.element.interpolation_points()))
    return phi_new

def check_convergence(phi: Function, Delta, V_n):
    r"""
    Check convergence of the level set function update.
    
    :param phi_old: Previous level set function.
    :param phi_new: Updated level set function.
    :param tol: Tolerance for convergence.
    :return: Boolean indicating convergence.
    """
    V_n_abs = ufl.sqrt(V_n ** 2)  
    
    nom_grad_phi = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8) 
    delta_phi = dirac_delta_cubic_plus(phi, Delta)
    
    rel_change_expr = V_n_abs * delta_phi * nom_grad_phi * dx
    
    Gamma = assemble_scalar(fem.form(rel_change_expr))
    return Gamma
#endregion 

def obj_strain_energy(mu, lmbda,
                      phi:Function,
                      Delta:float,
                      u:Function,
                      v:Function):
    r"""
    Compute the strain energy objective function. 
    (on the region where phi > 0)
    
    J = \int_{\Omega} \sigma(u) : \epsilon(u) * H(\Phi(x)) d\Omega

    :param phi: Level set function.
    :param u: Displacement field.
    :param material_model: Material model.
    :param body_force: Body force (optional).
    :param traction: Traction force (optional).
    :return: Strain energy functional.
    """
    epsilon_v = strain(v)
    sigma_u = compute_effective_stress(u, phi, Delta)
    W = inner(sigma_u, epsilon_v) * heaviside_cubic(phi, Delta)
    return W 


def main():
    V_TARGET = 0.6   # 45% of initial volume fraction
    iterations = 200 # 10 its for testing purpose 
    
    # caution : DOFs belongs to V_phi, not V, for boundary load, we need to preserve the level set function at the boundary points
    fixed_dofs_v = fem.locate_dofs_geometrical(V, fixed_end)
    bc_fixed = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_dofs_v, V)
    bcs = [bc_fixed]
    
    # initialize level set function from SDF
    # Create a uniform distribution of holes across the beam
    # 4 holes in x-direction, 2 holes in y-direction with reduced radius to avoid overlap
    sdf = fem.Function(V_phi)
    centers, radii = place_holes_grid(4, 2, radius=0.01, margin=0.1)
    sdf_values = initialize_sdf_field(msh, centers, radii)
    sdf.x.array[:] = sdf_values[:]
    phi = level_set_from_sdf(sdf, phi_value=0.0)
    
    u = ufl.TrialFunction(V)  # displacement field
    v = ufl.TestFunction(V)    
    w = ufl.TrialFunction(V)  # adjoint displacement field  
    
    # create output directory
    if not os.path.exists("./output"):
        os.mkdir("./output")
    
    with io.XDMFFile(MPI.COMM_WORLD, f"./output/level_set_evolution.xdmf", "w") as xdmf:
        # write the initial level set function 
        xdmf.write_mesh(msh)
        phi, _ = reinitialize_level_set(phi, nsteps=200, verbose=False)
        
        # every time, the phi is the thing we need to update  
        for iter in range(iterations):
            # get the cell size function h
            h = fem.Function(V_phi) 
            h_expr = ufl.CellDiameter(msh) 
            h.interpolate(fem.Expression(h_expr, V_phi.element.interpolation_points())) 
            h_min = np.min(h.x.array)
            Delta = 1.0 * h_min   # smoothing range for Heaviside and Dirac delta function  
            
            # --- Solve primal and adjoint problem --- 
            a, L = construct_fem_system(u, v, phi=phi, Delta=Delta, bcs=bcs)
            fem_problem = LinearProblem(a, L, bcs=bcs)
            u_sol = fem_problem.solve()     # displacement solution
            
            a_adj, L_adj = construct_adjoint_system(w, v, u_sol, phi, Delta=Delta, bcs=bcs) 
            fem_problem_adj = LinearProblem(a_adj, L_adj, bcs=bcs)
            w_sol = fem_problem_adj.solve()  # solve the adjoint problem   
            
            fixed_dofs_phi = fem.locate_dofs_geometrical(V_phi, lambda x : np.logical_or(fixed_end(x), load_domain_expr(x, Delta=Delta)))
            # --- Compute level set velocity field V_n --- 
            V_n = compute_level_set_opt(V_phi, phi, Delta, u_sol, w_sol, fixed_dofs=fixed_dofs_phi, vol_target=V_TARGET)
            V_max = np.max(np.abs(V_n.x.array)) + 1e-8 
            
            # ---   CFL condition for time step -----------
            dt = h_min /(1.0 * V_max + 1e-8)  # regularize the velocity term 
            
            # ============ write the u_sol to file ================= 
            phi.name = "level_set"
            u_sol.name = "displacement"
            w_sol.name = "adjoint_displacement"
            V_n.name = "level_set_velocity"
            xdmf.write_function(phi, t=iter)
            
            # ============ update the level set function ================= 
            phi_new = update_level_set(phi, V_n, fixed_dofs=fixed_dofs_phi, dt=dt) 
            phi_new, _ = reinitialize_level_set(phi_new, nsteps=100, verbose=False)
            phi.x.array[:] = phi_new.x.array[:] # update the level set function 
            
            # check convergence 
            strain_e = obj_strain_energy(mu, lmbda, phi, Delta, u_sol, u_sol)
            strain_e_func = fem.Function(V_phi)
            strain_e_func.interpolate(fem.Expression(strain_e, V_phi.element.interpolation_points()))
            strain_e_func.name = "strain_energy_density"
            xdmf.write_function(strain_e_func, t=iter)
            strain_energy = assemble_scalar(fem.form(strain_e * dx)) 
            
            # save intermediate results
            vol_frac = volume_fraction(msh, phi, Delta)
            print(f"Iter: {iter}, v_max : {V_max} using dt: {dt}, Volume Fraction: {vol_frac:.4f}, Strain Energy: {strain_energy:.4f}  ")  
            tol =  check_convergence(phi, Delta, V_n)
            if tol < 1e-3:
                print("Converged!")
                break
            else:
                print("tol =", tol)
            
        # write the final level set function
        xdmf.write_function(phi, t=iterations)
         
                
if __name__ == "__main__": 
    main()
