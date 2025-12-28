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
import basix
import numpy as np
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

"""
Level set method for topology optimization using beam
"""
outer_space  = dfx.mesh.create_rectangle(MPI.COMM_WORLD, [[0. , -0.5], [1., 0.5]], [50, 50], mesh.CellType.triangle)
# calculate SDF for the beam 
x = ufl.SpatialCoordinate(outer_space)

mat = MaterialProperty(E=2000e9, nu=0.3)

msh = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, -0.1], [0.8, 0.1]], [20, 10], mesh.CellType.triangle)
V_out = fem.functionspace(outer_space, ("CG", 1))
V = fem.functionspace(msh, ("CG", 1, ))
u = fem.Function(V)
v = ufl.TestFunction(V)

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
    
sdf = fem.Function(V_out)
sdf.interpolate(beam_sdf)
phi = control_fun_from_sdf(sdf) 


