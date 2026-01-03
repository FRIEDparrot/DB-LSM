from math import e
from ufl import (
    FunctionSpace, TrialFunction, TestFunction,
    grad, div, dx, inner, conditional, lt, gt, Constant, atan, pi,
)
import ufl
from dolfinx import fem, mesh, io 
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
from typing import Tuple, List 

os.chdir(os.path.dirname(__file__)) 

"""
Level set Topology optimization solver 
"""

mat_prop = MaterialProperty(E=200e9, nu=0.3)
mu, lmbda = mat_prop.mu, mat_prop.lmbda

cx, cy = 0.5, 0.0
hx, hy = 0.5, 0.15
elx, ely = 50, 20 

# Create mesh
msh = mesh.create_rectangle(MPI.COMM_WORLD, [[cx-hx, cy-hy], [cx + hx, cy + hy]], [elx, ely])
f = fem.Constant(msh, (0.0, 0.0)) # body force = density * gravity  
transaction = fem.Constant(msh, (0.0, -1.5e6)) # transaction force  


def beam_sdf(x):
    """
    True signed Euclidean distance function for the rectangle
    [0, 1] x [-0.15, 0.15].
    Negative inside, positive outside.
    """
    # Shift coordinates to rectangle-centered frame
    qx = np.abs(x[0] - cx) - hx
    qy = np.abs(x[1] - cy) - hy
    # Outside distance (Euclidean)
    outside = np.sqrt(np.maximum(qx, 0.0)**2 + np.maximum(qy, 0.0)**2)

    # Inside distance (negative)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside

def boundary_load_region(x):
    r"""Define the load region on the bottom face at the right edge"""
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


def construct_fem_system(u, v, phi, bcs: List[Any]):
    r"""Construct the FEM system for linear elasticity.
    
    ..math :: 
        a(u, v , phi) = L(v, phi) 
        \sigma (u) : \epsilon(v) * H(\Phi(x)) d\Omega = \int_{\Omega} f \cdot v d\Omega + \int_{\Gamma_N} t \cdot v 
    """
    epsilon_u = strain(u)
    epsilon_v = strain(v)
    sigma_u = 2 * mu * epsilon_u + lmbda * ufl.tr(epsilon_u) * ufl.Identity(len(u)) 
    
    grad_phi_nom = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8)
    
    a = inner(sigma_u, epsilon_v) * heaviside(phi) * ufl.dx
    L = inner(f, v) * heaviside(phi) * ufl.dx + inner(transaction, v) * dirac_delta(phi) * grad_phi_nom * ds_load(1)
    return a, L

def construct_adjoint_system(w, v, u, phi, bcs: List[Any]):
    r"""
    Solve the adjoint displacement field w.
    
    ..math :: 
        a(v, w, phi) = <J_u(u, phi), v>  
        \int_{\Omega} \sigma(v) : \epsilon(w) * H(\Phi(x)) d\Omega = \int_{\Omega} sigma(u) : \epsilon(v) * H(\Phi(x)) d\Omega 
        
    Note : 
        J_u = \int  \sigma : epsilon(v) * H(\Phi(x)) d\Omega 
    """
    a_adj = obj_strain_energy_density(mu, lmbda, phi, v, w) * ufl.dx
    L_adj = obj_strain_energy_density(mu, lmbda, phi, u, v) * ufl.dx
    return a_adj, L_adj

#region "Helper functions"    
def obj_strain_energy(mu, lmbda,
                      phi:Function,
                      u:Function):
    r"""
    Compute the strain energy objective function. 
    (on the region where phi > 0)
    
    J = \int_{\Omega} 0.5 * \sigma(u) : \epsilon(u) * H(\Phi(x)) d\Omega 

    :param phi: Level set function.
    :param u: Displacement field.
    :param material_model: Material model.
    :param body_force: Body force (optional).
    :param traction: Traction force (optional).
    :return: Strain energy functional.
    """
    # calculate strain and stress 
    epsilon_u = strain(u)
    sigma_u = 2.0 * mu * epsilon_u + lmbda * div(u) * ufl.Identity(len(u)) 
    W = 0.5 * inner(sigma_u, epsilon_u) * heaviside(phi) * ufl.dx
    return W

def obj_strain_energy_density(mu, lmbda, phi, u, v):
    r"""
    Compute the strain energy density function. 

    .. math::
        F = d/d\eps J = \sigma(u) : \epsilon(v) * H(\Phi(x))
    
    :param phi: Level set function.
    :return: Strain energy density functional.
    """
    sigma_u = stress(mu, lmbda, u)
    epsilon_v = strain(v)
    F = inner(sigma_u, epsilon_v) * heaviside(phi)
    return F

def control_fun_from_sdf(sdf:Function, phi_value=0.0):
    """
    Create an isosurface level set from a signed distance function.

    :param sdf: Signed distance function.
    :param iso_value: Isovalue for the level set.
    :return: Level set function. (ufl expression)
    """
    V = sdf.function_space
    iso_expr = -sdf + phi_value 
    iso = fem.Function(V) 
    iso.interpolate(fem.Expression(iso_expr, V.element.interpolation_points()))
    return iso 

def volume_fraction(domain: mesh.Mesh, phi: Function):
    r"""
    Compute the volume fraction of the material defined by the level set function.

    :param iso: Level set function.
    
    ..math ::
        V_f = \frac{\int_{\Omega} H(\Phi(x)) d\Omega   
    
    :return: Volume fraction.
    """
    volume_material = fem.assemble_scalar(fem.form(heaviside(phi) * ufl.dx))
    volume_all = fem.assemble_scalar(fem.form(1.0 * ufl.dx(domain)))
    return volume_material / volume_all

def compute_level_set_opt(V: FunctionSpace, phi: Function, u_sol: Function, w_sol: Function):
    r"""
    Compute the sensitivity (beta) of the objective function with respect to the level set.
    
    :param V: Function space for velocity field.
    :param phi: Level set function.
    :param u_sol: Displacement solution.
    :param w_sol: Adjoint displacement solution.
    :return: Velocity field for level set update. 
    """
    # V must be 2D/3D vector function space
    V_n = ufl.TrialFunction(V)  # scalar function V_n on every isoline Psi  
    psi = TestFunction(V)
    
    F = obj_strain_energy_density(mu, lmbda, phi, u_sol, u_sol)
    W = obj_strain_energy_density(mu, lmbda, phi, u_sol, w_sol) 
    
    abs_grad_phi = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8) 
    curvature = div(grad(phi)/abs_grad_phi) 
    
    # compute sensitivity beta 
    beta = F - W + inner(f, w_sol) - inner(transaction, w_sol) * curvature 
    mu_lsm = fem.Constant(msh, 1.0) 
    # numerator of lmbda 
    lmbda_lsm_num = assemble_scalar(
        fem.form(1.0 / mu_lsm **2 * beta * dirac_delta(phi, 0.01) * abs_grad_phi * dx)
    )
    # denominator of lmbda
    lmbda_lsm_den = assemble_scalar(
        fem.form(1.0 / mu_lsm **2 * dirac_delta(phi, 0.01) * abs_grad_phi * dx)
    )
    lmbda_lsm = - lmbda_lsm_num / lmbda_lsm_den
    lmbda_p = ufl.max_value(lmbda_lsm, 0.0)
    
    # compute the LSM update function for Velocity field  
    a_lsm = inner(mu_lsm **2 * V_n, psi) * dx
    L_lsm = inner((beta  + lmbda_p) * dirac_delta(phi, 0.01), psi) * dx
    
    bc_dofs = fem.locate_dofs_geometrical(V, lambda x: fixed_end(x))  
    bc = fem.dirichletbc(fem.Constant(msh, 0.0), bc_dofs, V)
    
    # for V_n there are no boundary condition (hold for any function psi) 
    problem_v = LinearProblem(a_lsm, L_lsm, bcs=[bc])
    
    V_n = problem_v.solve()
    return V_n
    
def update_level_set(
    phi0: Function, 
    V_n: Function,
    fixed_dofs: List[int]=None,
    dt: float=1e-5):
    r"""
    Spread the velocity field defined on the level set to the entire domain.
    
    Solve the standard level set equation:
    .. math::
        \frac{ \partial \Phi }{ \partial t } + V_{n}(x) \left| \nabla \Phi \right| = 0
    
    boundary conditions:
        V_n(x) = 0 on fixed boundary
    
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
    
    expr_update = phi0 - dt * V_n * grad_phi_nom 
    # evalutate the expresssion and write to a new function
    phi_new.interpolate(fem.Expression(expr_update, V.element.interpolation_points()))
    return phi_new

def check_convergence(phi: Function, V_n, tol=1e-3):
    r"""
    Check convergence of the level set function update.
    
    :param phi_old: Previous level set function.
    :param phi_new: Updated level set function.
    :param tol: Tolerance for convergence.
    :return: Boolean indicating convergence.
    """
    V_n_abs = ufl.sqrt(V_n ** 2)  
    grad_phi_nom = ufl.sqrt(inner(grad(phi), grad(phi)) + 1e-8) 
    rel_change_expr = V_n_abs * dirac_delta(phi) * grad_phi_nom * ufl.dx
    
    Gamma = assemble_scalar(fem.form(rel_change_expr))
    return Gamma < tol 
#endregion 

def main():
    # function space for U
    V = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim, )))
    # function space for level set phi and V_n
    V_phi = fem.functionspace(msh, ("Lagrange", 1)) 
    
    fixed_dofs = fem.locate_dofs_geometrical(V, fixed_end) 
    bc_fixed = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_dofs, V)
    bcs = [bc_fixed]
    
    # initialize level set function from SDF 
    sdf = fem.Function(V_phi)
    sdf.interpolate(lambda x: beam_sdf(x))
    phi = control_fun_from_sdf(sdf, phi_value=0.0)
    
    u = ufl.TrialFunction(V)  # displacement field
    v = ufl.TestFunction(V)    
    w = ufl.TrialFunction(V)  # adjoint displacement field  
    
    # create output directory
    if not os.path.exists("./output"):
        os.mkdir("./output") 
        
    with io.XDMFFile(MPI.COMM_WORLD, f"./output/level_set_evolution.xdmf", "w") as xdmf:
        # write the initial level set function 
        xdmf.write_mesh(msh)
        phi.name = "level_set"
        xdmf.write_function(phi, t=0)
        
        # every time, the phi is the thing we need to update  
        for iter in range(20):
            # get the cell size function h
            h = fem.Function(V_phi) 
            h_expr = ufl.CellDiameter(msh) 
            h.interpolate(fem.Expression(h_expr, V_phi.element.interpolation_points())) 
            h_min = np.min(h.x.array)
            
            # --- Solve primal and adjoint problem --- 
            a, L = construct_fem_system(u, v, phi=phi, bcs=bcs)
            fem_problem = LinearProblem(a, L, bcs=bcs)
            u_sol = fem_problem.solve()     # displacement solution  
            a_adj, L_adj = construct_adjoint_system(w, v, u_sol, phi, bcs=bcs) 
            fem_problem_adj = LinearProblem(a_adj, L_adj, bcs=bcs)
            w_sol = fem_problem_adj.solve()  # solve the adjoint problem             
            u_sol.name = "displacement"
            w_sol.name = "adjoint_displacement"
            
            V_n = compute_level_set_opt(V_phi,  phi, u_sol, w_sol)
            V_max = np.max(np.abs(V_n.x.array)) + 1e-8  
            #  CFL condition for time step 
            dt = h_min / (V_max * 1.0 + 1e-8)
            phi_new = update_level_set(phi, V_n, fixed_dofs=fixed_dofs, dt=dt) 
            phi.x.array[:] = phi_new.x.array[:]
            
            # save intermediate results
            vol_frac = volume_fraction(msh, phi)
            strain_energy = assemble_scalar(fem.form(obj_strain_energy(mu, lmbda, phi, u_sol)))
            print(f"Iter: {iter}, using dt: {dt}, Volume Fraction: {vol_frac:.4f}, Strain Energy: {strain_energy:.4f}")
            xdmf.write_function(phi, t=iter + 1)        
            
            if check_convergence(phi, V_n, tol=1e-3):
                print("Converged!")
                break            
    
if __name__ == "__main__": 
    main()