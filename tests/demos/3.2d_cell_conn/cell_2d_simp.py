import gmsh
import numpy as np 
from dolfinx import fem, mesh, io, plot, nls, la
from mpi4py import MPI
import os 
import ufl
 
from cellgen.mechanics import strain, stress, stress_e 
from cellgen.materials import StructuralSteel
from cellgen.plot import plotter
from cellgen.top.simp import SIMPOptimizationProblem
from dolfinx.io import gmshio 

os.chdir(os.path.dirname(__file__))

"""
2D Cell Connectivity Problem using SIMP method.  
[-1.5, -0.5] cell1 
[-0.5, 0.5] solid region (design region for connection)
[0.5, 1.5] cell2
"""

file="cell2d.msh"
msh,_,_ = gmshio.read_from_msh(file, comm=MPI.COMM_WORLD)
gdim = msh.geometry.dim

def load_boundary(x):
    return np.isclose(x[0], -1.5) 

def fixed_boundary(x):
    return np.isclose(x[0], 1.5)

def design_domain(x):
    x_min = -0.5
    x_max = 0.5
    return (x[0] > x_min) & (x[0] < x_max) 

# Density is cellwise constant
V0 = fem.functionspace(msh, ("DG", 0))

# Create facet tags for load boundary
tdim = msh.topology.dim
fdim = tdim - 1
msh.topology.create_connectivity(fdim, tdim)
facet_tags = mesh.meshtags(msh, fdim, 
                           mesh.locate_entities_boundary(msh, fdim, load_boundary),
                           np.full(len(mesh.locate_entities_boundary(msh, fdim, load_boundary)), 1, dtype=np.int32))

ds_load = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags, subdomain_id=1)

class Cell2DConnectivityProblem(SIMPOptimizationProblem):
    def __init__(self, mat, msh, V0, vol_frac = 0.5, penalty = 3.5, filter_radius = 0.02, design_domain_func=None):
        super().__init__(mat, msh, V0, vol_frac, penalty, filter_radius, design_domain_func)
        self.V = fem.functionspace(msh, ("Lagrange", 1, (gdim,)))
        
        # Store boundary conditions
        u_fixed = np.zeros(gdim, dtype=np.float64)
        fdim = msh.topology.dim - 1
        fixed_facets = mesh.locate_entities_boundary(msh, fdim, fixed_boundary)
        self.bcs = [fem.dirichletbc(u_fixed, fem.locate_dofs_topological(self.V, fdim, fixed_facets), self.V)]
        self.ds_load = ds_load
        
    def compute_displacement(self, lmbda, mu):
        # Define trial and test functions
        u = ufl.TrialFunction(self.V)
        v = ufl.TestFunction(self.V)
        
        # Traction force on load boundary
        traction = np.zeros(gdim, dtype=np.float64)
        traction[0] = 100.0
        t = fem.Constant(self.msh, traction)
        
        # Weak form
        epsilon_u = strain(u)
        sigma_u = stress_e(lmbda, mu, epsilon_u)
        a = ufl.inner(sigma_u, strain(v)) * ufl.dx
        L = ufl.inner(t, v) * self.ds_load
        
        # Solve
        problem = fem.petsc.LinearProblem(a, L, bcs=self.bcs)
        u_sol = problem.solve()
        
        # import pyvista as pv 
        # plotter = pv.Plotter()
        # grid = pv.UnstructuredGrid(*plot.vtk_mesh(self.msh))
        # grid.point_data["displacement"] = u_sol.x.array.reshape((-1, gdim))
        # plotter.add_mesh(grid, scalars="displacement", show_edges=True, cmap="viridis")
        # plotter.show()
        
        return u_sol

problem = Cell2DConnectivityProblem(
    StructuralSteel, msh, V0,
    vol_frac=0.3,
    design_domain_func=design_domain  # ← This is the key
)

# fix 2 cells as solid parts
problem.set_non_design_density(lambda x: x[0] < -0.5, 1.0)  # Cell 1
problem.set_non_design_density(lambda x: x[0] > 0.5, 1.0)   # Cell 2 

rho = problem.solve(max_iteration=50)
