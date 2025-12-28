import numpy as np
from mpi4py import MPI
import dolfinx as dfx
from dolfinx import mesh, fem,  jit, la
from dolfinx.fem.petsc import LinearProblem
from scipy.optimize import minimize
from pyadjoint.tape import stop_annotating
import ufl

# Create mesh and function space
domain = mesh.create_unit_square(MPI.COMM_WORLD, 32, 32)
V = fem.functionspace(domain, ("Lagrange", 1))
x, y = ufl.SpatialCoordinate(domain) 

def on_boundary(x):
    return np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0) | np.isclose(x[1], 0.0) | np.isclose(x[1], 1.0)

# Boundary condition: u = 0 on boundary
u_bc = fem.dirichletbc(fem.Constant(domain, 0.0), fem.locate_dofs_geometrical(V, on_boundary), V)

# Initial guess 0 to initialize the vector 
f = fem.Function(V, name="Control")
f.interpolate(lambda x: np.zeros_like(x[0])) 
d = fem.Constant(domain, 1.0)  # Desired state 

# Regularization parameter
alpha = fem.Constant(domain, 1e-6)

def forward(f):
    """Solve the forward problem: -Δu = f with u = 0 on boundary"""
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = f * v * ufl.dx
    
    problem = LinearProblem(a, L, bcs=[u_bc])
    return problem.solve()

def objective(f):
    """Compute J = 0.5 * ||u - d||^2 + 0.5 * alpha * ||f||^2"""
    u = forward(f)   # solve the equation to get u 
    J_form = 0.5 * (u - d)**2 * ufl.dx + 0.5 * alpha * f**2 * ufl.dx
    J = fem.assemble_scalar(fem.form(J_form))
    return J

# Compute initial objective
with stop_annotating():
    J_initial = objective(f)
    if MPI.COMM_WORLD.rank == 0:
        print(f"Initial objective: {J_initial:.6e}")

J = objective(f)

# Optimize using L-BFGS-B 
ndofs = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
f0 = np.zeros(ndofs, dtype=np.float64) 
f_opt_vec = minimize(J, f, options={"disp": True, "maxiter": 50})

f_opt = fem.Function(V, name="Optimized Control")
f_opt.x.array[:] = f_opt_vec.x

# Compute final objective
with stop_annotating():
    J_final = objective(f_opt)
    if MPI.COMM_WORLD.rank == 0:
        print(f"\n=== Test Results ===")
        print(f"Initial objective: {J_initial:.6e}")
        print(f"Final objective: {J_final:.6e}")
        print(f"Reduction: {(J_initial - J_final)/J_initial * 100:.2f}%")
        
        # Test assertions
        assert J_final < J_initial, f"Objective should decrease"
        reduction_ratio = (J_initial - J_final) / J_initial
        assert reduction_ratio > 0.10, f"Expected at least 10% reduction, got {reduction_ratio*100:.2f}%"
        print("\n✓ All tests passed!")
