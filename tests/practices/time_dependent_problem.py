import numpy as np
import dolfinx as dfx
from dolfinx import mesh
from dolfinx.fem import (Function, functionspace,
                         Constant, dirichletbc,
                         locate_dofs_topological)
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import XDMFFile
from petsc4py import PETSc
from mpi4py import MPI
import ufl
from ufl import dx, grad, dot, div, tr, SpatialCoordinate, inner

if PETSc.ScalarType == np.complex128:
    print("Using complex type")
    solver_dtype = np.complex128
else:
    print("Complex type not supported, using real type")
    solver_dtype = np.float64

import os 

os.chdir(os.path.dirname(__file__))

T = 1.0
num_steps = 600
dt = T / num_steps

# PETSc.KSP()
# define the mesh
msh = mesh.create_unit_square(MPI.COMM_WORLD, 96, 96, mesh.CellType.triangle)
V = functionspace(msh, ("Lagrange", 1))
x = SpatialCoordinate(msh)


class analytical_solution:
    def __init__(self, t):
        self.t = t

    def __call__(self, x):
        return 1 + x[0] ** 2 + x[1] ** 2 + self.t

    # define the function

def main():
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    u_init = analytical_solution(0)

    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    # define the right-hand term
    f = Constant(msh, np.float64(-3.0))

    # define the boundary conditions
    boundary_facets = mesh.exterior_facet_indices(msh.topology)
    boundary_dofs = locate_dofs_topological(V, fdim, entities=boundary_facets)

    u_h = None

    u_D = Function(V)
    u_n = Function(V, dtype=solver_dtype)

    F = (u - u_n) * v * dx + dt * (inner(grad(u), grad(v)) - f * v) * dx
    a = ufl.lhs(F)
    L = ufl.rhs(F)

    # step_forward the linear system
    bc1 = dirichletbc(u_D, boundary_dofs)
    problem = LinearProblem(a, L, bcs=[bc1], petsc_options_prefix="fem",
                            petsc_options={"ksp_type": "preonly", "pc_type": "lu"})

    # Create single XDMF file for all outputs
    with XDMFFile(msh.comm, "heat_solution_combined.xdmf", "w") as xdmf_file:
        # Write mesh information
        xdmf_file.write_mesh(msh)

        # Create function for exact solution
        u_exact = Function(V, dtype=solver_dtype)

        # Create function for error field
        u_error = Function(V, dtype=solver_dtype)

        print(f"{'Step':<6} {'Time':<8} {'L2 Error':<15} {'Max Error':<15}")
        print("-" * 50)
        for i in range(num_steps):
            current_time = i * dt + dt

            # Dynamically  Update boundary condition for current time
            u_D.interpolate(analytical_solution(current_time))

            # in the first time step, use u_0 for u_n interpolate
            if i == 0:
                u_n.interpolate(analytical_solution(0))
            else:
                pass

            u_h = problem.solve()

            # **copy solution from previous step**
            u_n.x.array[:] = u_h.x.array

            #------------------------- Error Analysis -------------------------#
            # Compute exact solution at current time
            u_exact.interpolate(analytical_solution(current_time))

            # Compute error field
            u_error.x.array[:] = u_h.x.array[:] - u_exact.x.array[:]

            # Compute L2 error
            error_L2 = np.sqrt(msh.comm.allreduce(
                dfx.fem.assemble_scalar(dfx.fem.form((u_h - u_exact) ** 2 * ufl.dx)),
                op=MPI.SUM))

            # Compute maximum error at nodes
            error_max = np.max(np.abs(u_error.x.array[:]))
            error_max_global = msh.comm.allreduce(error_max, op=MPI.MAX)

            # Print error information
            if msh.comm.rank == 0:
                print(f"{i + 1:<6} {current_time:<8.4f} {error_L2:<15.2e} {error_max_global:<15.2e}")

                # Write solutions to XDMF file (every 10 steps to reduce file size)
            if i % 50 == 0 or i == num_steps - 1:
                # Set names for the functions
                u_h.name = "FEM_Solution"
                u_exact.name = "Exact_Solution"
                u_error.name = "Error_Field"

                # Write all three functions to the same XDMF file
                xdmf_file.write_function(u_h, current_time)
                xdmf_file.write_function(u_exact, current_time)
                xdmf_file.write_function(u_error, current_time)

if __name__ == "__main__":
    main()