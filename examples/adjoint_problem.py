from firedrake.adjoint import (
    ReducedFunctional, Control, continue_annotation, pause_annotation,
)
from firedrake import (
    project, UnitSquareMesh, VectorFunctionSpace, FunctionSpace, TestFunction, SpatialCoordinate,
    Function, Constant, DirichletBC, inner, grad, dx, solve, assemble,
    sin, pi, NonlinearVariationalProblem, NonlinearVariationalSolver, as_vector,
    UnitIntervalMesh, ProgressBar,
)
from firedrake import get_working_tape
from pyadjoint import stop_annotating

tape = get_working_tape()
tape.progress_bar = ProgressBar

continue_annotation()
n = 30
mesh = UnitIntervalMesh(n)
timestep = Constant(1.0/n)
steps = 10

x, = SpatialCoordinate(mesh)
V = FunctionSpace(mesh, "CG", 2)
ic = project(sin(2.*pi*x), V, name="ic")

J = assemble(ic*ic*dx)
tape.visualise(output='tape_graph.dot', launch_tensorboard=False)
pause_annotation()



J_h = ReducedFunctional(J, Control(ic))   # register an J controlled by J_h (make it a functional)
u2 = Function(V, name="u2")
u2.interpolate(sin(x * pi)) # use a new u
J2 = J_h(u2)

# this will be recorded in tape
dJ = J_h.derivative()
tape.visualise(output='tape_graph_derived.dot', launch_tensorboard=False) 
stop_annotating()
