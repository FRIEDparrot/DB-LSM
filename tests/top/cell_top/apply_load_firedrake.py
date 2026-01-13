import firedrake as fd 
import os 
from cell_generation import (
    VOLUMES_SOLID,
    TOP_FACES,
    BOTTOM_FACES,
    LEFT_SYM_FACES,
    RIGHT_SYM_FACES,
    FRONT_SYM_FACES,
    BACK_SYM_FACES,
    OTHER_FACES,
)
from cellgen.materials.material import MaterialProperty

os.chdir(os.path.dirname(__file__))

ds_top = fd.ds(TOP_FACES)
ds_bottom = fd.ds(BOTTOM_FACES)
ds_left = fd.ds(LEFT_SYM_FACES)
ds_right = fd.ds(RIGHT_SYM_FACES)
ds_front = fd.ds(FRONT_SYM_FACES)
ds_back = fd.ds(BACK_SYM_FACES) 
ds_other = fd.ds(OTHER_FACES) 

def load_mesh():
    filename = "./cell_conn.msh"
    msh = fd.Mesh(filename)
    return msh 

mesh = load_mesh() 

VS = fd.VectorFunctionSpace(load_mesh(), "CG", 1)
VU = fd.VectorFunctionSpace(load_mesh(), "CG", 1)
periodic_func_x = fd.Function(VU)   # masterslave function x 
periodic_func_y = fd.Function(VU)   # masterslave function y



# create a masterslave condition 
fd.DirichletBC(VS, fd.Constant((1, 1, 1)), ds_right).apply(periodic_func_x)
fd.DirichletBC(VS, fd.Constant((-1, -1, -1)) , ds_left).apply(periodic_func_x)

# fd.DirichletBC(VS, 1, ds_front).apply(periodic_func_y) 
# fd.DirichletBC(VS, -1, ds_back).apply(periodic_func_y)
