
from level_set import (
    beam_sdf,
    circle_sdf,
    place_holes_grid,
    level_set_from_sdf,
    construct_fem_system,
    construct_adjoint_system,
    load_domain,
    load_domain_expr,
    update_level_set,
    initialize_sdf_field,
)
from cellgen.core.material import MaterialProperty
from dolfinx import mesh, fem, io
from mpi4py import MPI 


mat_prop = MaterialProperty(E=200e9, nu=0.3)
mu, lmbda = mat_prop.mu, mat_prop.lmbda

cx, cy = 0.5, 0.0
hx, hy = 0.5, 0.15
elx, ely = 100, 40
# Create mesh
msh = mesh.create_rectangle(MPI.COMM_WORLD, [[cx-hx, cy-hy], [cx + hx, cy + hy]], [elx, ely])
f = fem.Constant(msh, (0.0, -1000.0)) # body force = density * gravity  
traction = fem.Constant(msh, (0.0, -1.5e6)) # transaction force  
# Locate boundary facets for load application
tdim = msh.topology.dim
fdim = tdim - 1
msh.topology.create_connectivity(fdim, tdim)
V1 = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim, ))) # function space for U 
V0 = fem.functionspace(msh, ("Lagrange", 1))  # function space for level set phi and V_n 


def main():
    V_TARGET = 0.6  # 80% of initial volume fraction
    iterations = 30 # 10 its for testing purpose  
    
    # caution : DOFs belongs to V_phi, not V, for boundary load, we need to preserve the level set function at the boundary points
    fixed_dofs_v = fem.locate_dofs_geometrical(V1, fixed_end)
    bc_fixed = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0)), fixed_dofs_v, V1)
    bcs = [bc_fixed]
    
    # initialize level set function phi
    sdf = fem.Function(V0)
    centers, radii = place_holes_grid(6, 3, radius=0.03, margin=0.06)
    sdf_values = initialize_sdf_field(msh, centers, radii)
    sdf.x.array[:] = sdf_values[:]
    
    # use sdf as phi 
    phi = level_set_from_sdf(sdf,  inverse=True)