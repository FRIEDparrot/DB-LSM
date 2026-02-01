from dolfinx import fem, mesh, io 
from mpi4py import MPI
from dolfinx.fem.petsc import LinearProblem
import numpy as np 
import ufl
import os 

from cellgen.materials import MaterialProperty
from cellgen.mechanics import strain, stressE_e

os.chdir(os.path.dirname(os.path.abspath(__file__)))

elx, ely = 70, 25
W, H = 1.0, 0.3
vol_frac = 0.4  # volume fraction
rho_min = 1e-3  # minimum density 
rho_max = 1.0   # maximum density
p = 3.5

mat = MaterialProperty(E=200e9, nu=0.3)
msh = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [W, H]], [elx, ely], cell_type=mesh.CellType.quadrilateral)    

V0 = fem.functionspace(msh, ("DG", 0))  # define function space for density variabl 
V1 = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim, )))  # define function space for displacements

rho = fem.Function(V0)  # density variable
rho.x.array[:] = vol_frac    # initialize density to solid material  (firstly, we can directly initialize it to vol_frac)
rho.name = "Density"

def fixed_point(x):
    return np.logical_and(np.isclose(x[0], W, atol=0.05), np.isclose(x[1], 0.0, atol=1e-6)) # Bottom-right corner

def symmetric_points(x):
    return np.isclose(x[0], 0.0, atol=1e-6)  # Middle horizontal line

def load_boundary(x):
    return np.logical_and(np.isclose(x[0], 0, atol=0.1), np.isclose(x[1], H, atol=1e-6))  # Bottom edge

fixed_dofs = fem.locate_dofs_geometrical(V1, fixed_point)
left_facets = mesh.locate_entities_boundary(msh, msh.topology.dim - 1, symmetric_points)
symm_dofs = fem.locate_dofs_topological(
    V1.sub(0),
    V1.mesh.topology.dim - 1,
    left_facets,
)
bc1 = fem.dirichletbc(np.array([0.0, 0.0]), fixed_dofs, V1)
bc2 = fem.dirichletbc(np.array([0.0]), symm_dofs, V1.sub(0))
bcs = [bc1, bc2]

# Define measure over load boundary
load_face_entities = np.unique(mesh.locate_entities_boundary(msh, 1, load_boundary))
if len(load_face_entities) == 0:
    raise RuntimeError("No load boundary entities found. Check the load_boundary function.")
load_face_tags = mesh.meshtags(
    msh, 1, load_face_entities, 
    np.ones(len(load_face_entities), dtype=np.int32)
)
ds_load = ufl.Measure("ds", domain=msh, subdomain_data=load_face_tags)


def effective_lame_params(E: float, nu: float, rho: fem.Function, penalty: float=3.5):
    """
    Compute Lamé parameters.
    
    Used for SIMP interpolation of material properties.
    """
    lmbda_func = fem.Function(rho.function_space)
    mu_func = fem.Function(rho.function_space)
    
    rho_arr = rho.x.array
    E_eff = E * (rho_min + (1 - rho_min) * rho_arr ** penalty)
    mu = E_eff / (2 * (1 + nu))
    lmbda = E_eff * nu / ((1 + nu) * (1 - 2 * nu))
    
    lmbda_func.x.array[:] = lmbda
    mu_func.x.array[:] = mu
    return lmbda_func, mu_func

def compute_displacement(rho: fem.Function, penalty: float=3.5):
    """
    Compute displacement field for given density distribution.
    
    OPTIMIZED: Use array operations for material interpolation
    """
    u = ufl.TrialFunction(V1)
    v = ufl.TestFunction(V1)
    f = fem.Constant(msh, (0.0, -1000.0))
    
    lmbda, mu = effective_lame_params(mat.E, mat.nu, rho, penalty=penalty)  
    epsilon_u = strain(u)
    epsilon_v = strain(v)
    sigma_u = stress_e(lmbda, mu, epsilon_u)
    
    a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
    L = ufl.inner(f, v) * ds_load
    
    # Use direct solver for small problems, iterative for large
    problem = LinearProblem(a, L, bcs=bcs, petsc_options={"ksp_type": "cg", "pc_type": "hypre"})
    
    u_sol = problem.solve()
    return u_sol

def compute_sensitivity(rho: fem.Function, u: fem.Function, penalty: float=4.0):
    """
    OPTIMIZED: Compute sensitivity using direct array operations
    """
    # Compute strain energy density directly
    rho_array = rho.x.array
    
    # Project strain energy to DG0 space
    epsilon = strain(u)
    
    # USE THE BASE MATERIAL WHEN COMPUTE SENSITIVITY  
    lmbda, mu = mat.lmbda, mat.mu
    # Compute compliance density
    c = ufl.inner(stress_e(lmbda, mu, epsilon), epsilon)
    
    # Project to DG0
    c_dg0 = fem.Function(V0)
    c_dg0.interpolate(fem.Expression(c, V0.element.interpolation_points()))
    
    # Vectorized sensitivity computation
    dc_drho_array = -penalty * (rho_array ** (penalty - 1)) * c_dg0.x.array
    
    dc_drho = fem.Function(V0)
    dc_drho.x.array[:] = dc_drho_array
    return dc_drho

def optimization_criteria(
    rho: fem.Function,
    dc_drho: fem.Function, 
    zeta: float=0.2,
):
    """
    The mesh is structured, so compute V by averaging densities.
    
    OPTIMIZED: Vectorized OC update with direct array operations
    """    
    rho_array = rho.x.array
    dc_array = dc_drho.x.array
    
    # Bisection for Lagrange multiplier
    ub, lb = 1e6, 1e-6
    
    while ub - lb > 1e-3:  # Fixed iterations instead of while loop
        Lmbda = 0.5 * (ub + lb)
        
        # Vectorized OC update: B_k = -dc/drho / Lambda
        B_k = -dc_array / Lmbda
        # Ensure B_k is positive before sqrt (clamp negative values)
        B_k = np.maximum(B_k, 1e-10)
        rho_new_array = rho_array * np.sqrt(B_k)
        
        # Apply move limits
        rho_new_array = np.maximum(rho_array * (1 - zeta), np.minimum(rho_array * (1 + zeta), rho_new_array))
        rho_new_array = np.maximum(rho_min, np.minimum(rho_max, rho_new_array))
        
        # Check volume constraint: average density should equal vol_frac
        volume = np.mean(rho_new_array) 
        
        if volume > vol_frac:
            lb = Lmbda
        else:
            ub = Lmbda
    
    # Final update
    Lmbda = 0.5 * (ub + lb)
    B_k = -dc_array / Lmbda
    B_k = np.maximum(B_k, 1e-10)
    rho_new_array = np.sqrt(B_k) * rho_array
    rho_new_array = np.maximum(rho_array * (1 - zeta), np.minimum(rho_array * (1 + zeta), rho_new_array))
    rho_new_array = np.maximum(rho_min, np.minimum(rho_max, rho_new_array))
    
    rho_sol = fem.Function(rho.function_space)
    rho_sol.x.array[:] = rho_new_array
    
    return rho_sol

def main():
    iterations = 60
    
    # Create XDMF file for output
    xdmf_file = io.XDMFFile(MPI.COMM_WORLD, "density_evolution.xdmf", "w")
    xdmf_file.write_mesh(msh)
    xdmf_file.write_function(rho, 0.0)
    
    
    for it in range(iterations):
        u = compute_displacement(rho, penalty=p)
        
        # OPTIMIZED: Use fast sensitivity computation
        dc_drho = compute_sensitivity(rho, u, penalty=p)
        
        # Update rho using vectorized operations
        rho_new = optimization_criteria(rho, dc_drho, zeta=0.2)
        # Compute change
        change = np.max(np.abs(rho_new.x.array - rho.x.array))
        if change < 1e-3:
            print(f"Converged after {it+1} iterations.")
            break
        rho.x.array[:] = rho_new.x.array[:]
        
        # Faster volume computation
        volume_frac = np.mean(rho.x.array)
        
        # Print statistics for debugging
        print(f"Iteration {it+1:3d} | Volume: {volume_frac:.4f} | "
              f"Density: min={rho.x.array.min():.4f}, max={rho.x.array.max():.4f}, "
              f"mean={rho.x.array.mean():.4f}")
            
        xdmf_file.write_function(rho, float(it + 1)) 
        
        
    
    xdmf_file.close()
    print("\nOptimization complete! Results saved to density_evolution.xdmf")

if __name__ == "__main__":
    main()