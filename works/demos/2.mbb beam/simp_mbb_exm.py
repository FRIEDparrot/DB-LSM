import dolfinx as dfx
from dolfinx import fem, mesh, io, plot 
from mpi4py import MPI
from dolfinx.fem.petsc import LinearProblem
import numpy as np 
import ufl
import os 
import pyvista as pv
import matplotlib.pyplot as plt
import cProfile
plt.switch_backend("TkAgg")


from cellgen.materials import MaterialProperty
from cellgen.mechanics import strain, stress_e
from cellgen.top.simp import SIMPOptimizationProblem
from cellgen.utils.util_functions import element_volumes

os.chdir(os.path.dirname(os.path.abspath(__file__)))

elx, ely = 80, 25 # number of elements in x and y directions 
W, H = 0.8, 0.25 
vol_frac = 0.4  # volume fraction
rho_min = 1e-3  # minimum density 
rho_max = 1.0   # maximum density
p = 3.5
iterations = 30 # number of optimization iterations 
radius = 0.05  # filter radius 

mat = MaterialProperty(E=200e9, nu=0.3)
msh = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [W, H]], [elx, ely], mesh.CellType.quadrilateral)

V0 = fem.functionspace(msh, ("DG", 0))  # define function space for density variabl 
V1 = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim, )))  # define function space for displacements

def roller_point(x):
    """
    Identify roller support point at bottom-right corner
    """
    return np.logical_and(np.isclose(x[0], W, atol=1e-6), np.isclose(x[1], 0.0, atol=1e-6)) # Bottom-right corner

def symmetric_points(x):
    return np.isclose(x[0], 0.0, atol=1e-6)  # Middle horizontal line

def load_boundary(x):
    return np.logical_and(np.isclose(x[0], 0, atol=0.05), np.isclose(x[1], H, atol=1e-6))  # Bottom edge


support_point = mesh.locate_entities_boundary(msh, 0, roller_point)
corner_points = mesh.locate_entities_boundary(msh, 0, roller_point)
fixed_dofs_corner = fem.locate_dofs_topological(
    V1.sub(1), 
    0,
    support_point)
left_facets = mesh.locate_entities_boundary(msh, msh.topology.dim - 1,symmetric_points)
symm_dofs = fem.locate_dofs_topological(
    V1.sub(0),
    msh.topology.dim - 1,
    left_facets,
)
bc1 = fem.dirichletbc(dfx.default_scalar_type(0.0), fixed_dofs_corner, V1.sub(1))
bc2 = fem.dirichletbc(dfx.default_scalar_type(0.0), symm_dofs, V1.sub(0))
bcs = [bc1, bc2]

# Define measure over load boundary 
load_face_entities = np.unique(mesh.locate_entities_boundary(msh, 1, load_boundary))
load_face_tags = mesh.meshtags(
    msh, 1, load_face_entities, 
    np.ones(len(load_face_entities), dtype=np.int32)
)
ds_load = ufl.Measure("ds", domain=msh, subdomain_data=load_face_tags)


class MBBOptimizationProblem(SIMPOptimizationProblem):
    def create_design_domain_mask(self):
        return None # No mask, entire domain is designable 
    
    def compute_displacement(self, lmbda, mu):
        u = ufl.TrialFunction(V1)
        v = ufl.TestFunction(V1)
        f = fem.Constant(msh, (0.0, -1000.0))
        
        epsilon_u = strain(u)
        epsilon_v = strain(v)
        sigma_u = stress_e(lmbda, mu, epsilon_u)
        
        a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        L = ufl.inner(f, v) * ds_load(1) # apply load on the defined boundary 
        
        # Use direct solver for small problems, iterative for large
        problem = LinearProblem(a, L, bcs=bcs, petsc_options={"ksp_type": "cg", "pc_type": "gamg"})
        u_sol = problem.solve()
        return u_sol
    
def main():
    problem = MBBOptimizationProblem(
        mat, msh, V0, vol_frac=vol_frac, penalty=p, filter_radius=radius,
    )
    problem.solve(max_iteration=iterations, filename="simp_mbb_result.xdmf")
    # cProfile.runctx("problem.solve(max_iteration=iterations, filename='simp_mbb_result.xdmf')", globals(), locals(), "Profile.prof")

if __name__ == "__main__":
    main()