from dolfinx import fem, mesh, io
from mpi4py import MPI 
import ufl 
import numpy as np
from cellgen.sdf import circle
from cellgen.sdf.sdf_functions import reinitialize_sdf
from cellgen.utils import min_mesh_size
import matplotlib.pyplot as plt 
from dolfinx.plot import vtk_mesh 
import pyvista as pv 
import os 

os.chdir(os.path.dirname(__file__))
save_path = "reinit_sdf.xdmf"

points = np.array([[0.0, 0.0], [1.0, 1.0]])
msh = mesh.create_rectangle(MPI.COMM_WORLD, points, [20, 20])
hmin = min_mesh_size(msh)

V = fem.functionspace(msh, ("CG", 1))   # discontinuous galerkin space of order 0
sdf = fem.Function(V)

x = msh.geometry.x
sdf_circ = circle(x, center=[0.5, 0.5], radius=0.3) 
sdf.x.array[:] = sdf_circ
# add the disturbance to the SDF inner and outer region 
disturbance_outer = 0.1 * np.sin(15 * x[:, 0]) * np.sin(10 * x[:, 1]) * (sdf_circ > 0.12)
disturbance_inner = 0.1 * np.sin(15 * x[:, 0]) * np.cos(10 * x[:, 1]) * (sdf_circ < -0.12)
sdf.x.array[:] += disturbance_outer - disturbance_inner  

with io.XDMFFile(MPI.COMM_WORLD, save_path, "w") as xdmf:
    xdmf.write_mesh(msh)
    xdmf.write_function(sdf, 0.0)
        
    # plot the function u
    topology, cell_types, geometry = vtk_mesh(msh)
    grid = pv.UnstructuredGrid(topology, cell_types, geometry)

    # reinitialize the SDF
    for i in range(10):
        sdf_reinit = reinitialize_sdf(sdf)
        xdmf.write_function(sdf_reinit, i + 1.0) 
        
    # test if the level set on \phi=0 changed after reinitialization 
    # Check that no points changed sign (crossed the zero level set)
    sign_original = np.sign(sdf.x.array)
    sign_reinit = np.sign(sdf_reinit.x.array)
    sign_changed = np.sum(sign_original != sign_reinit)
    
    assert sign_changed == 0, f"Zero level set interface changed: {sign_changed} points changed sign after reinitialization"
    
    # Additionally verify that the gradient magnitude is close to 1 (signed distance property)
    grad_sdf = ufl.grad(sdf_reinit)
    grad_norm = ufl.sqrt(ufl.dot(grad_sdf, grad_sdf))
    
    # Project gradient norm to DG0 space for evaluation
    DG0 = fem.functionspace(msh, ("DG", 0))
    grad_norm_proj = fem.Function(DG0)
    grad_norm_expr = fem.Expression(grad_norm, DG0.element.interpolation_points())
    grad_norm_proj.interpolate(grad_norm_expr)
    
    # Check gradient magnitude is close to 1 (within reasonable tolerance)
    grad_deviation = np.abs(grad_norm_proj.x.array - 1.0).max()
    assert grad_deviation < 0.4, f"Gradient magnitude deviates too much from 1: max deviation = {grad_deviation}"
    