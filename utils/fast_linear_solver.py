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
    pc = solver.getPC()
    pc.setType(PETSc.PC.Type.LU)  # LU factorization
    pc.setFactorSolverType("mumps")

    # MUMPS-specific options via PETSc options DB
    opts = PETSc.Options()
    opts["mat_mumps_icntl_14"] = 80  # memory relaxation (%), raise if OOM
    opts["mat_mumps_icntl_24"] = 1  # detect null pivots (robustness)
    opts["mat_mumps_icntl_28"] = 2  # parallel analysis (vs sequential)
    opts["mat_mumps_icntl_29"] = 2  # ParMetis for parallel ordering (vs 1=PT-SCOTCH)

    solver.setFromOptions()  # allow command line override of solver options

    solver.solve(b, u.x.petsc_vec)
    u.x.scatter_forward()
    
    # Clean up PETSc objects explicitly
    solver.destroy()
    A.destroy()
    b.destroy()


class LinearSolver:
    """Cache PETSc solver across iterations, reusing symbolic factorization."""
    def __init__(self, comm, a, bcs):
        a_form = fem.form(a)
        self.a_form = a_form
        self.bcs = bcs
        self.A = assemble_matrix(a_form, bcs=bcs)
        self.A.assemble()

        self.solver = PETSc.KSP().create(comm)
        self.solver.setOperators(self.A)
        self.solver.setType(PETSc.KSP.Type.PREONLY)
        pc = self.solver.getPC()
        pc.setType(PETSc.PC.Type.LU)
        # Tell MUMPS to reuse the symbolic factorization (sparsity never changes)
        pc.setFactorSolverType("mumps")

        # MUMPS-specific options via PETSc options DB
        opts = PETSc.Options()
        opts["mat_mumps_icntl_14"] = 80  # memory relaxation (%), raise if OOM
        opts["mat_mumps_icntl_24"] = 1  # detect null pivots (robustness)
        opts["mat_mumps_icntl_28"] = 2  # parallel analysis (vs sequential)
        opts["mat_mumps_icntl_29"] = 2  # ParMetis for parallel ordering (vs 1=PT-SCOTCH)

        self.solver.setFromOptions()
        self.solver.setUp()  # do symbolic analysis once

    def solve(self, L_form, u: fem.Function) -> None:
        # Zero and reassemble A in-place (reuses allocation + symbolic ordering)
        self.A.zeroEntries()
        assemble_matrix(self.A, self.a_form, bcs=self.bcs)
        self.A.assemble()

        b = assemble_vector(L_form)
        apply_lifting(b, [self.a_form], bcs=[self.bcs])
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        set_bc(b, self.bcs)

        self.solver.solve(b, u.x.petsc_vec)
        u.x.scatter_forward()
        b.destroy()

    def destroy(self):
        self.solver.destroy()
        self.A.destroy()