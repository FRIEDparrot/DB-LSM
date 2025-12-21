import firedrake as fd
from firedrake import (
    UnitSquareMesh, FunctionSpace, SpatialCoordinate,
    TrialFunction, TestFunction, Function, VTKFile,
    cos, pi, grad, dx, inner, solve, DirichletBC,
    Constant,
)
from firedrake.pyplot import triplot
import matplotlib.pyplot as plt
import pyvista as pv
from ufl import interval
from pyadjoint import Block, OverloadedType, AdjFloat


def fun(x, y):
    return (1.0 + 8.0 * pi ** 2) * cos(2.0 * pi * x) * cos(2.0 * pi * y)

mesh = UnitSquareMesh(10, 10)
V = FunctionSpace(mesh, "CG", 2)
u = TrialFunction(V)
v = TestFunction(V)

f = Function(V)
x, y = SpatialCoordinate(mesh)
f.interpolate(fun(x, y))

# solve the equation
a = inner(grad(u), grad(v)) * dx(mesh) + inner(u, v) * dx(mesh)
L = inner(f, v) * dx(mesh)

# Create a Function to store the solution
u_solution = Function(V)
solve(a == L, u_solution, solver_parameters={"ksp_type": "cg", "pc_type": "ilu"})

# save paraview format
VTKFile("helmholtz.pvd").write(u_solution)

from firedrake.pyplot import tripcolor, tricontour
fig, axes = plt.subplots()
colors = tripcolor(u_solution, axes=axes)
contour = tricontour(u_solution, levels=10, colors="black", axes=axes)
fig.colorbar(colors)
plt.show()


DirichletBC(V, Constant(0.0), "on_boundary")