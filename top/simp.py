import dolfinx as dfx
from dolfinx import fem, mesh, io, plot 
from mpi4py import MPI
from dolfinx.fem.petsc import LinearProblem
import numpy as np 
import ufl
import os 
import pyvista as pv
import matplotlib.pyplot as plt
plt.switch_backend("TkAgg")

from cellgen.materials import MaterialProperty
from cellgen.mechanics import strain, stress_e
from cellgen.top import ElementSensitivityFilter
from cellgen.utils.util_functions import element_volumes


os.chdir(os.path.dirname(os.path.abspath(__file__)))

elx, ely = 80, 25
W, H = 0.8, 0.25 
vol_frac = 0.4  # volume fraction
rho_min = 1e-3  # minimum density 
rho_max = 1.0   # maximum density
p = 3.5
iterations = 40
radius = 0.05  # filter radius 

mat = MaterialProperty(E=200e9, nu=0.3)
msh = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [W, H]], [elx, ely], mesh.CellType.quadrilateral)    

V0 = fem.functionspace(msh, ("DG", 0))  # define function space for density variabl 
V1 = fem.functionspace(msh, ("Lagrange", 1, (msh.topology.dim, )))  # define function space for displacements

rho = fem.Function(V0)     # density variable
rho.x.array[:] = vol_frac  # initialize density to solid material  (firstly, we can directly initialize it to vol_frac)
rho.name = "Density"

def roller_point(x):
    """
    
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

def effective_lame_params(E: float, nu: float, rho: fem.Function, penalty: float=3.5):
    """
    Compute Lamé parameters.
    
    Used for SIMP interpolation of material properties.
    """    
    rho_arr = rho.x.array
    E_eff = E * (rho_min + (1 - rho_min) * rho_arr ** penalty)
    mu = E_eff / (2 * (1 + nu))
    lmbda = E_eff * nu / ((1 + nu) * (1 - 2 * nu))
    
    lmbda_func = fem.Function(rho.function_space)
    mu_func = fem.Function(rho.function_space) 
    lmbda_func.x.array[:] = lmbda
    mu_func.x.array[:] = mu
    return lmbda_func, mu_func

def compute_displacement(rho: fem.Function, penalty: float=3.5):
    """
    Compute displacement field for given density distribution.
    
    CAUTION: WE COMPUTE THE DISPLACEMENT OF CURRENT STRUCTURE
    """
    u = ufl.TrialFunction(V1)
    v = ufl.TestFunction(V1)
    f = fem.Constant(msh, (0.0, -1000.0))
    
    epsilon_u = strain(u)
    epsilon_v = strain(v)
    lmbda, mu = effective_lame_params(mat.E, mat.nu, rho, penalty=penalty)
    sigma_u = stress_e(lmbda, mu, epsilon_u)
    
    a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
    L = ufl.inner(f, v) * ds_load(1) # apply load on the defined boundary 
    
    # Use direct solver for small problems, iterative for large
    problem = LinearProblem(a, L, bcs=bcs, petsc_options={"ksp_type": "cg", "pc_type": "hypre"})
    u_sol = problem.solve()
    return u_sol

def compute_sensitivity(rho: fem.Function, u: fem.Function, penalty: float=3.5):
    """
    OPTIMIZED: Compute sensitivity using direct array operations
    """
    # Compute strain energy density directly
    V = rho.function_space
    rho_array = rho.x.array
    
    # Compute compliance density
    epsilon = strain(u)
    sigma  = stress_e(mat.lmbda, mat.mu, epsilon) 
    c = ufl.inner(sigma, epsilon)  #  E_{ijkl}^0 \epsilon_{ij}   \epsilon_{kl} 
    c_func = fem.Function(V)
    c_form = fem.Expression(c, V.element.interpolation_points())
    c_func.interpolate(c_form)
    
    # Project to DG0
    dc_drho = fem.Function(V)
    dc_drho.x.array[:] = -penalty *  (1.0 - rho_min) * rho_array ** (penalty - 1.0) * c_func.x.array
    return dc_drho
    
def optimization_criteria(
    rho: fem.Function,
    dc_drho: fem.Function, 
    zeta: float=0.2,
    precision: float=0.001,
    lmbda_range: tuple=(1e-10, 1e5),
    lmbda_precision: float=1e-8,
):
    """
    Vectorized OC update with global volume constraint enforced by bisection on Λ.
    """
    V = rho.function_space
    rho_array = rho.x.array
    V_array = element_volumes(V.mesh)
    volume_tot = np.sum(V_array)
    dc_array = dc_drho.x.array
    lb, ub = lmbda_range 
    
    Lmbda = 0.5 * (lb + ub)   # Initialize Lagrange multiplier
    iter = 0 
    while ub - lb > lmbda_precision and iter < 40:  # Fixed iterations instead of while loop
        # Ensure B_k is positive before sqrt (clamp negative values) 
        Lmbda = 0.5 * (ub + lb)
            
        # Vectorized OC update: B_k = -dc/drho / Lambda
        B_k = np.maximum(-dc_array / Lmbda, 1e-10)
        rho_new_arr = rho_array * np.sqrt(B_k)
        rho_new_arr = np.clip(np.clip(rho_new_arr, rho_array * (1 - zeta), rho_array * (1 + zeta)), rho_min, rho_max)
        
        # **Use new rho to compute vfrac**
        vfrac = np.sum(rho_new_arr * V_array) / volume_tot # total mass
        if vfrac > vol_frac:
            lb = Lmbda
        else:
            ub = Lmbda
            
        # Stop if target volume is reached within tolerance 
        if np.abs(vfrac - vol_frac) <= precision:
            break
        iter += 1
    Lmbda = 0.5 * (ub + lb)
    B_k =  np.maximum(-dc_array / Lmbda, 1e-10)
    rho_sol_array = rho_array * np.sqrt(B_k)
    rho_sol_array = np.clip(np.clip(rho_sol_array, rho_array * (1 - zeta), rho_array * (1 + zeta)), rho_min, rho_max)
    
    # check the volume constraint
    current_volume = np.sum(rho_sol_array * V_array) / volume_tot
    if np.abs(np.sum(current_volume -  vol_frac))  > 0.05:
        print(
            "Warning: Volume constraint not satisfied! Try to change lmbda_range."
            "current volume:", current_volume, "target volume:", vol_frac
        )
        
    rho_sol = fem.Function(rho.function_space)
    rho_sol.x.array[:] = rho_sol_array
    return rho_sol

def main():
    filter = ElementSensitivityFilter(msh, rmin=radius, p=1.0)
    
    plotter = pv.Plotter()
    grid = pv.UnstructuredGrid(*plot.vtk_mesh(msh))
    grid.cell_data["Density"] = rho.x.array  # Initialize density data
    plotter.add_mesh(grid, scalars="Density", cmap="viridis", show_edges=True, clim=[0.0, 1.0])
    plotter.view_xy()   # Set view to XY plane 
    plotter.show(auto_close=False, interactive_update=True)
    
    with dfx.io.XDMFFile(MPI.COMM_WORLD, "simp_optimization_results.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(rho, 0.0)
        for it in range(iterations):
            u = compute_displacement(rho, penalty=p)
            dc_drho = compute_sensitivity(rho, u, penalty=p)
            dc_drho_filtered = filter.apply_to_function(dc_drho)
            
            # Update rho using vectorized operations
            rho_new = optimization_criteria(rho, dc_drho_filtered, zeta=0.2)
            
            # Compute change
            change = np.max(np.abs(rho_new.x.array - rho.x.array))
            if change < 1e-3:
                print(f"Converged after {it+1} iterations.")
                break
            rho.x.array[:] = rho_new.x.array[:]
            
            # Faster volume computation
            rho_array = rho.x.array
            V_array = element_volumes(msh)
            volume_frac = np.sum(rho_array * V_array) / np.sum(V_array) 
            
            # Print statistics for debugging
            print(f"Iteration {it+1:3d} | Volume: {volume_frac:.4f} | "
                f"Density: min={rho.x.array.min():.4f}, max={rho.x.array.max():.4f}, "
                f"mean={rho.x.array.mean():.4f}"
                f" | Change: {change:.6f}"
            )
            grid.cell_data["Density"] = rho.x.array
            
            plotter.update() # Update the plotter with new density values
            xdmf.write_function(rho, it + 1)
    plotter.close()
    print("\nOptimization complete")

if __name__ == "__main__":
    main()