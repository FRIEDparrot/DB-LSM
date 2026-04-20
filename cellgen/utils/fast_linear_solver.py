from dolfinx import fem
from dolfinx.fem.petsc import (
    assemble_matrix,
    assemble_vector,
    apply_lifting,
    set_bc
)
from petsc4py import PETSc

def solve_linear_problem(
    a, L, u:fem.Function, bcs: list,
) -> None :
    """
    Use PETSc's direct solvers to step_forward the linear problem defined by bilinear
    form ``a`` and linear form ``L``.

    Parameters
    ----------
    a : ufl.Form
        Bilinear form of the system.
    L : ufl.Form
        Linear form of the system.
    u : fem.Function
        Function to store the solution.
    bcs : list
        Boundary conditions.
    """
    comm = u.function_space.mesh.comm
    
    a_form = fem.form(a)
    L_form = fem.form(L)
    A = assemble_matrix(a_form, bcs=bcs)
    A.assemble()
    b = assemble_vector(L_form)
    apply_lifting(b, [a_form], bcs=[bcs])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    set_bc(b, bcs)

    solver = PETSc.KSP().create(comm)
    solver.setOperators(A)
    solver.setType(PETSc.KSP.Type.PREONLY)  # direct step_forward
    solver.getPC().setType(PETSc.PC.Type.LU)  # LU factorization
    solver.setFromOptions()  # allow command line override of solver options

    solver.solve(b, u.x.petsc_vec)
    u.x.scatter_forward()
    
    # Clean up PETSc objects explicitly
    solver.destroy()
    A.destroy()
    b.destroy()
