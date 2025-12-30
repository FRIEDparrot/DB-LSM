import dolfinx as dfx
from dolfinx import fem, mesh, io
import ufl
from mpi4py import MPI 
from petsc4py import PETSc
from cellgen.core.material import MaterialProperty
from cellgen.core.level_set import (
    control_fun_from_sdf,
    spread_velocity,
)
from cellgen.core.mechanical import (
    mises_stress, strain_energy, strain, stress
)
import basix
import numpy as np
import os
from dolfinx.fem.petsc import (
    assemble_vector,
    assemble_matrix,   # use PEtSc matrix assembly, not import from dfx.fem
    apply_lifting,
)

os.chdir(os.path.dirname(os.path.abspath(__file__)))

"""
Level set method for topology optimization using beam
"""
def solve_beam_fem(V:fem.FunctionSpace, msh):
    mat = MaterialProperty(E=2000e9, nu=0.3)
    mu, lmbda = mat.mu, mat.lmbda
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    # apply 100N force at the right-bottom point
    traction = fem.Constant(msh, (0., -100.)) 

    def fixed_boundary(x):
        return np.isclose(x[0], 0) 

    bc_dofs = fem.locate_dofs_geometrical(V, fixed_boundary)
    bc = fem.dirichletbc(
        np.array([0., 0.], dtype=dfx.default_scalar_type), 
        bc_dofs, V)

    # ========= apply force at right-bottom vertex =========== 
    def load_point_locate(x):
        """
        The point where force applied
        """
        return np.logical_and(np.isclose(x[0], 0.8), np.isclose(x[1], -0.1))

    load_point = mesh.locate_entities_boundary(msh, 0, load_point_locate)
    point_meshtags = mesh.meshtags(msh, 0, load_point, np.array(load_point)) 

    # construct the FEM equation 
    a = strain_energy(mu, lmbda, u, v) 
    L = ufl.inner(fem.Constant(msh, (0.0, 0.0)), v) * ufl.dx   # Zero body force

    # ========= Apply point load to the solution vector =========== 
    # Find the DOFs at the load point (x and y dof)
    load_dofs_x = fem.locate_dofs_topological(V.sub(0), 0, load_point)  # x-component
    load_dofs_y = fem.locate_dofs_topological(V.sub(1), 0, load_point)  # y-component 

    # ------ assemble the system  manually -------
    a_form, L_form = fem.form(a), fem.form(L)   
    A = assemble_matrix(a_form, bcs=[bc]) 
    A.assemble()   # Finalize the matrix assembly 
    b = assemble_vector(L_form)

    # FIRST: Add point load to b
    if len(load_dofs_y) > 0:
        b.array[load_dofs_y[0]] = traction.value[1]  # Apply y-component of the traction 
    if len(load_dofs_x) > 0:
        b.array[load_dofs_x[0]] = traction.value[0]  # Set x-component of the traction to 0

    # solve the linear system (b.array is Petsc vector)
    apply_lifting(b, [a_form], bcs=[[bc]])    # Apply boundary conditions to the vector 
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    bc.set(b.array)  # must apply the Dirichlet boundary conditions after the ghost update.  

    # LinearProblem is incompatible with manual force injection 
    solver = PETSc.KSP().create(msh.comm)
    solver.setOperators(A)
    solver.setType(PETSc.KSP.Type.PREONLY) 
    solver.getPC().setType(PETSc.PC.Type.LU)  

    uh = fem.Function(V)
    solver.solve(b,uh.x.petsc_vec)
    uh.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
    return uh 

def initalize_sdf(V: fem.FunctionSpace, msh: mesh.Mesh):
    x = ufl.SpatialCoordinate(msh)
    tdim = msh.topology.dim
    fdim = tdim - 1  
    # calculate SDF for the beam
    def beam_sdf(x):
        # x has shape (gdim, npoints)
        x0 = x[0]
        x1 = x[1]
        # elementwise min of the four expressions
        return np.maximum.reduce([
            x0 - 0.8,
            -x0,
            x1 - 0.1,
            -0.1 - x1,
        ]).reshape(1, -1)  # shape (1, npoints) 
    
    sdf = fem.Function(V)
    sdf.interpolate(beam_sdf)
    phi = control_fun_from_sdf(sdf)  
    return sdf, phi

def main():
    msh = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, -0.1], [0.8, 0.1]], [20, 10], mesh.CellType.triangle)
    tdim = msh.topology.dim
    fdim = tdim - 1
    V = fem.functionspace(msh, ("CG", 1, (tdim,))) # vector function space for displacement 


if __name__ == "__main__":
    main()
