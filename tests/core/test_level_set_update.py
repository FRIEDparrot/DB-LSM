from dolfinx import fem, mesh, io
import numpy as np 
from mpi4py import MPI 
import os 
from cellgen.core.level_set_example import update_level_set

os.chdir(os.path.dirname(os.path.abspath(__file__)))

msh = mesh.create_unit_square(MPI.COMM_WORLD, 10, 10) 
V = fem.functionspace(msh, ("CG", 1))
phi = fem.Function(V)  

r = 0.3
cx, cy = 0.5, 0.5 
def circ_sdf(x):
    return np.sqrt((x[0] - cx)**2 + (x[1] - cy)**2) - r

# set the initial level set function to a circle 
phi.interpolate(lambda x:circ_sdf(x) * -1) # inside is negative, outside is positive 
phi.name = "level_set_function"

def test_update_level_set(V_n=0.1, dt = 0.1, iter_num=10):
    phi_old = phi.copy()
    # Define a simple velocity field that moves the level set function to the right
    # Time step
    with io.XDMFFile(MPI.COMM_WORLD, "level_set_update.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        sdf_func = fem.Function(V) 
        sdf_func.x.array[:] = phi.x.array * -1.0
        xdmf.write_function(sdf_func, 0.0)  # sdf value 
        for iter in range(iter_num):
            phi_old.x.array[:] = phi.x.array 
            
            phi_new = update_level_set(phi, V_n, None, dt)
            phi.x.array[:] = phi_new.x.array 
            sdf_func.x.array[:] = phi.x.array * -1.0
            xdmf.write_function(sdf_func, (iter + 1) * dt)  # show progression in the output file

if __name__ == "__main__":
    test_update_level_set(V_n = 0.1, iter_num=40)