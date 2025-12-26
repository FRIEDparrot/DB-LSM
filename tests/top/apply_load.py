"""
Compression analysis of periodic lattice structures using DOLFINx. 
Applies compression load on top face, fixed BC on bottom, and periodic BCs on sides.
"""

import dolfinx as dfx
from mpi4py import MPI
from dolfinx import fem 
from dolfinx.fem import (
    locate_dofs_geometrical,
    locate_dofs_topological,
)
from dolfinx.io import (
    gmshio,
    XDMFFile,
    VTKFile,
)
from dolfinx.mesh import (
    meshtags, 
    locate_entities_boundary,
)
import ufl
import numpy as np
from petsc4py import PETSc
from cellgen.core.material import MaterialProperty
from dolfinx_mpc import (
    MultiPointConstraint, 
    LinearProblem as MPCLinearProblem,
    )
import cellgen.core.mechanical as mech
import os 

os.chdir(os.path.dirname(__file__))

VOLUMES_SOLID = 1
TOP_FACE = 2
BOTTOM_FACE = 3
RIGHT_SYM_FACES = 4
LEFT_SYM_FACES = 5
FRONT_SYM_FACES = 6
BACK_SYM_FACES = 7
OTHER_FACES = 8

    
def periodic_relation_x(x):
    """
    from slave to master in x-direction 
    """
    out = x.copy()
    out[0] += 1.0 
    return out 

def periodic_relation_y(x):
    """
    from slave to master in y-direction 
    """
    out = x.copy()
    out[1] += 1.0 
    return out 

# avoid the edges/corners conflict in periodic BCs 
def periodic_boundary_x(x):
    """
    define slave boundaries (array-safe)
    """
    on_plane = np.isclose(x[0], -0.5, atol=1e-8)
    on_corner = np.logical_or(np.isclose(x[1], -0.5, atol=1e-8), np.isclose(x[1], 0.5, atol=1e-8))
    return np.logical_and(on_plane, np.logical_not(on_corner))

def periodic_boundary_y(x):
    """
    define slave boundaries (array-safe)
    """
    on_plane = np.isclose(x[1], -0.5, atol=1e-8)
    on_corner = np.logical_or(np.isclose(x[0], -0.5, atol=1e-8), np.isclose(x[0], 0.5, atol=1e-8))
    return np.logical_and(on_plane, np.logical_not(on_corner))

def apply_compression_simulation(
    mesh_file="./cell_conn.msh",
    domain_load=1e6, 
    output_file="compression_results.xdmf"
):
    """
    Main function to run compression analysis.
    
    Parameters:
    -----------
    mesh_file : str
        Path to mesh file
    domain_load : float
        N/m^2 load applied on top face (compression)
    output_file : str
        Output file for results
    """
    
    # ============== MATERIAL PROPERTIES ==============
    mat = MaterialProperty(nu=0.3, E=200e9, rho=7850)  # Steel properties
    lmbda = mat .lambda_
    mu = mat .mu
    
    print(f"Material properties: E={mat .E/1e9:.1f} GPa, nu={mat .nu}")
    print(f"Lamé parameters: λ={lmbda/1e9:.1f} GPa, μ={mu/1e9:.1f} GPa")
    
    # ============== LOAD MESH ==============
    print(f"Loading mesh from {mesh_file}...")
    msh, cell_markers, facet_markers = gmshio.read_from_msh(
        mesh_file, MPI. COMM_WORLD, gdim=3
    )
    
    mesh_dim = msh.geometry.dim
    V = fem.functionspace(msh, ("Lagrange", 1, (mesh_dim,)))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    
    # ======= APPLY BOUNDARY CONDITIONS ============== 
    # 1. Fixed bottom face (all components = 0)
    bottom_facets = facet_markers.find(BOTTOM_FACE)
    bottom_dofs = fem.locate_dofs_topological(V, mesh_dim-1, bottom_facets) 
    u_fix = np.zeros(mesh_dim, dtype=PETSc.ScalarType)
    bc_bottom = fem.dirichletbc(u_fix, bottom_dofs, V)
    
    # 2. Periodic boundary conditions (handled via constraints in DOLFINx) 
    mpc = MultiPointConstraint(V, dtype=PETSc.ScalarType)
    mpc.create_periodic_constraint_geometrical(
        V, 
        periodic_boundary_x,
        periodic_relation_x,
        [bc_bottom])
    
    mpc.create_periodic_constraint_geometrical(
        V,
        periodic_boundary_y,
        periodic_relation_y,
        [bc_bottom])
    mpc.finalize() 
    bcs = [bc_bottom] # [bc_bottom, bc_left, bc_back]
    
    # ============== WEAK FORM ==============
    # For proper implementation, create elasticity tensor
    epsilon_u = mech.strain(u)
    epsilon_v = mech.strain(v)
    
    # Correct bilinear form using stress-strain relationship
    sigma_u = mech.stress(mu, lmbda, u)
    a = ufl.inner(sigma_u, mech.strain(v)) * ufl.dx
    
    # Create measure for top face
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_markers)
    ds_top = ds(TOP_FACE) 
    # Traction vector (compression in -z direction)
    traction = fem.Constant(msh, PETSc.ScalarType((0., 0., -domain_load)))
    
    # Note: This applies force density.  To get total force, we should normalize by area
    # For simplicity, using direct force value - adjust as needed
    L = ufl.dot(traction, v) * ds_top
    problem = MPCLinearProblem(
        a, L, mpc, bcs=bcs,
        petsc_options={
            "ksp_type":  "preonly",
            "pc_type": "lu",
        }
    )
    uh = problem.solve()
    
    # ============== POST-PROCESSING ============== 
    # Compute stress and strain fields 
    W_stress = fem.functionspace(msh, ("CG", 1))  # use CG, 1 for scalar fields 
    
    # Compute von Mises stress
    sigma = mech.stress(mu, lmbda, uh)
    sigma_vm_expr = mech.mises_stress(sigma)
    
    sigma_vm = fem.Function(W_stress, name="von_Mises_stress")
    sigma_vm_expr_compiled = fem.Expression(sigma_vm_expr, W_stress.element. interpolation_points())
    sigma_vm.interpolate(sigma_vm_expr_compiled)
    
    # Compute von Mises strain
    epsilon = mech.strain(uh)
    epsilon_vm_expr = mech.mises_strain(epsilon)
    
    epsilon_vm = fem.Function(W_stress, name="von_Mises_strain")
    epsilon_vm_expr_compiled = fem.Expression(epsilon_vm_expr, W_stress.element.interpolation_points())
    epsilon_vm.interpolate(epsilon_vm_expr_compiled)
    
    # Calculate total displacement magnitude
    u_magnitude = fem.Function(W_stress, name="displacement_magnitude")
    u_mag_expr = ufl.sqrt(ufl.dot(uh, uh))
    u_mag_compiled = fem.Expression(u_mag_expr, W_stress.element.interpolation_points())
    u_magnitude.interpolate(u_mag_compiled)
    
    # ============== OUTPUT RESULTS ==============
    print(f"Writing results to {output_file}...")
    
    # Use VTK instead of XDMF to avoid ParaView compatibility issues
    vtk_file = output_file.replace(".xdmf", ".pvd")
    with VTKFile(msh.comm, vtk_file, "w") as vtk:
        vtk.write_function(uh)
        vtk.write_function(sigma_vm)
        vtk.write_function(epsilon_vm)
        vtk.write_function(u_magnitude)
    
    print(f"VTK output written to {vtk_file}")
    
    # ============== PRINT SUMMARY ==============
    print("\n" + "="*60)
    print("SIMULATION SUMMARY")
    print("="*60)
    
    # Get max displacement
    max_disp = np.max(np.abs(uh. x. array))
    print(f"Maximum displacement:  {max_disp*1e3:.4f} mm")
    
    # Get max von Mises stress
    max_stress = np.max(sigma_vm.x.array)
    print(f"Maximum von Mises stress: {max_stress/1e6:.2f} MPa")
    
    # Get max von Mises strain  
    max_strain = np. max(epsilon_vm.x. array)
    print(f"Maximum von Mises strain: {max_strain*100:.4f} %")
    
    print("="*60)
    
    return uh, sigma_vm, epsilon_vm

    
if __name__ == "__main__":
    apply_compression_simulation(
        mesh_file="./cell_conn.msh",
        domain_load=1e6,  # 1 MPa compression
        output_file="compression_results.xdmf"
    )