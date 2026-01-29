from ast import Del
import dolfinx
from dolfinx.io import gmshio
from dolfinx import default_scalar_type, fem, mesh
from dolfinx.fem.petsc import LinearProblem
from sympy import solve
import ufl
import numpy as np 
import gmsh
from scipy.spatial import cKDTree 
from cellgen.materials import StructuralSteel
from cellgen.mechanics import strain, effective_stress_phi, mises_stress
from cellgen.sdf import load_mesh_from_file, dig_holes_2d, place_holes_spacing
from cellgen.top import LevelSetConfig, LevelSetOptimProblem
from cellgen.utils import Region, dirac_delta_cp
from mpi4py import MPI
import os 

"""
This file use a 2D cell with transition connection region 
It firstly uses gmsh to create cell and intialize connection region. 
"""
os.chdir(os.path.dirname(os.path.abspath(__file__))) 

meshfile = "./cell2d.msh"
overlap = 0.2 
conn_region = 0.4
transition_region = 0.4
Delta = 0.05   # for dirac delta function 

def fixed_boundary(x):
    return np.isclose(x[0], 1-overlap/2, atol=Delta)

def fixed_sdf(x):
    return np.logical_or(
        x[0]<=(-transition_region + overlap/2),
        x[0]>=(transition_region - overlap/2) 
    )

def load_region(x):
    return np.isclose(x[0], - 1.0 + overlap/2, atol=Delta)

# ---------------------------------------------------- 
def extract_boundary_segments():
    # All 1D entities (curves)
    curves = gmsh.model.getEntities(1)
    segments = []

    for dim, tag in curves:
        # Get the mesh nodes on this curve
        node_tags, coords, _ = gmsh.model.mesh.getNodes(dim, tag)
        pts = coords.reshape(-1, 3)
        segments.append(pts)

    return np.vstack(segments)

def resample_boundary(points, n_samples=100_000):
    idx = np.random.choice(len(points), size=n_samples, replace=True)
    return points[idx]

def compute_sdf_from_samples(query_points, boundary_samples):
    tree = cKDTree(boundary_samples[:, :2])
    dists, _ = tree.query(query_points[:, :2])
    return -dists    # all interior -> negative

class CellConnProblem2D(LevelSetOptimProblem):
    def __init__(self, config: LevelSetConfig):
        # Define level set configuration
        msh, _, _ = gmshio.read_from_msh(meshfile, MPI.COMM_WORLD)
        V0 = fem.functionspace(msh, ("P", 1))
        # since the mesh is a 2D mesh, use vector function space with 2 components
        self.V1 = fem.functionspace(msh, ("P", 1, (msh.geometry.dim,)))
        fixed_dofs = fem.locate_dofs_geometrical(V0, fixed_sdf)
        
        super().__init__(StructuralSteel, msh, V0, fixed_dofs, config)
        
        # define load vector 
        self.f = fem.Constant(self.msh, (-1000.0, 0.0, 0.0)) # strentching load in x direction
        fixed_dofs_u = fem.locate_dofs_geometrical(self.V1, fixed_boundary)
        self.bcs = [fem.dirichletbc(fem.Constant(msh, (0.0, 0.0, 0.0)), fixed_dofs_u, self.V1)]
    
    def create_sdf(self):
        """
        Create SDF from boundary sampling using gmsh, then dig holes at the hole domain.
        """
        gmsh.initialize()
        gmsh.open(meshfile)

        # Step 1: extract boundary nodes
        boundary_nodes = extract_boundary_segments()

        # Step 2: dense sampling
        boundary_samples = resample_boundary(boundary_nodes, n_samples=100_000)

        # Step 3: query mesh nodes
        x = self.msh.geometry.x
        base_sdf = compute_sdf_from_samples(x, boundary_samples)
        gmsh.finalize()
        x_2d = x[:, :2]
        hole_domain = Region([-transition_region/2, 0, transition_region/2, 1], dim=2)
        centers, radii = place_holes_spacing(hole_domain, spacing=0.2, radius=0.02, margin=0.15)
        sdf_array = dig_holes_2d(x_2d, base_sdf, centers, radii) 
        
        sdf = fem.Function(self.V0)
        sdf.x.array[:] = sdf_array
        
        with dolfinx.io.XDMFFile(MPI.COMM_WORLD, "sdf_conn2d.xdmf", "w") as xdmf:
            xdmf.write_mesh(self.msh)
            xdmf.write_function(sdf, 0.0)
            
        return sdf
    
    def chi(self, phi):
        chi = fem.Function(self.V0)  
        chi.interpolate(lambda x: load_region(x).astype(default_scalar_type))
        return chi  
    
    def compute_structural_displacement(self, phi):
        u = ufl.TrialFunction(self.V1)
        v = ufl.TestFunction(self.V1)
        mu, lmbda = self.mat.mu, self.mat.lmbda
        
        sigma_u = effective_stress_phi(mu, lmbda, u, phi)
        epsilon_v = strain(v) 
        
        nom_grad_phi = ufl.sqrt(ufl.inner(ufl.grad(phi), ufl.grad(phi)) + 1e-8)
        
        a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        L = self.chi(phi) * ufl.inner(self.f, v) *  nom_grad_phi * dirac_delta_cp(phi, Delta) * ufl.dx
        problem = LinearProblem(a, L, bcs=self.bcs, petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
        u_sol = problem.solve()
        return u_sol

def main():
    config = LevelSetConfig(
        target_volume=0.7,
        volume_penalty=100.0,
        max_iterations=300,
        velocity_factor=0.5, 
        tol=1e-20,
    )
    problem = CellConnProblem2D(config)
    problem.solve()
    
if __name__ == "__main__":
    main()