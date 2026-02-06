from turtle import pen
from dolfinx import fem, mesh, io
import numpy as np
from abc import abstractmethod, ABC
import ufl 
import pyvista as pv
from dolfinx.la import InsertMode
from mpi4py import MPI
import time

from cellgen.utils import element_volumes
from cellgen.materials import MaterialProperty
from cellgen.mechanics import strain, stress_e
from cellgen.top import ElementSensitivityFilter


def effective_lame_params(
    E: float, nu: float, rho: fem.Function, penalty: float=3.5,
    rho_min: float=1e-3, rho_max: float=1.0):
    """
    Compute Lamé parameters.
    
    Used for SIMP interpolation of material properties.
    """    
    rho_arr = rho.x.array
    E_eff = E * (rho_min + (rho_max - rho_min) * rho_arr ** penalty)
    mu = E_eff / (2 * (1 + nu))
    lmbda = E_eff * nu / ((1 + nu) * (1 - 2 * nu))
    
    lmbda_func = fem.Function(rho.function_space)
    mu_func = fem.Function(rho.function_space)
    lmbda_func.x.array[:] = lmbda
    mu_func.x.array[:] = mu
    return lmbda_func, mu_func


def optimization_criteria(
    rho: fem.Function,
    elem_vols: np.ndarray,
    dc_drho: fem.Function,
    vol_frac: float, 
    zeta: float=0.2,
    precision: float=0.001,
    lmbda_range: tuple=(1e-10, 1e5),
    lmbda_precision: float=1e-8,
    rho_min: float=1e-3,
    rho_max: float=1.0,
):
    """
    Vectorized OC update with global volume constraint enforced by bisection on Λ.
    
    Args:
        rho (fem.Function): Current density function.
        dc_drho (fem.Function): Sensitivity of the objective function w.r.t.
            the density.
        vol_frac (float): Target volume fraction.
        zeta (float, optional): Move limit for density update. Defaults to 0. 
        precision (float, optional): Tolerance for volume constraint satisfaction.
            Defaults to 0.001.
        lmbda_range (tuple, optional): Initial range for Lagrange multiplier 
            bisection. Defaults to (1e-10, 1e5).
        lmbda_precision (float, optional): Tolerance for Lagrange multiplier
            bisection. Defaults to 1e-8.
    
    Returns:
        fem.Function: Updated density function after OC update.
    """
    V = rho.function_space
    rho_array = rho.x.array
    V_array = elem_vols
    volume_tot = np.sum(V_array)
    dc_array = dc_drho.x.array
    lb, ub = lmbda_range 
    
    Lmbda = 0.5 * (lb + ub)   # Initialize Lagrange multiplier
    iter = 0 
    while ub - lb > lmbda_precision and iter < 60:  # Fixed iterations instead of while loop
        # Ensure B_k is positive before sqrt (clamp negative values) 
        Lmbda = 0.5 * (ub + lb)
            
        # Vectorized OC update: B_k = -dc/drho / Lambda
        B_k = np.maximum(-dc_array / Lmbda, 1e-10)
        rho_new_arr = rho_array * np.sqrt(B_k)
        rho_new_arr = rho_new_arr = np.clip(
            rho_array * np.sqrt(B_k),
            np.maximum(rho_min, rho_array * (1 - zeta)),
            np.minimum(rho_max, rho_array * (1 + zeta))
        )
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

class SIMPOptimizationProblem(ABC):
    """
    Container for SIMP optimization problem data.
    """
    def __init__(
        self,
        mat: MaterialProperty,
        msh: mesh.Mesh,
        V0: fem.FunctionSpace,
        vol_frac: float = 0.5,
        penalty: float=3.5,
        filter_radius: float=0.02,
        design_domain_func=None,
    ):
        self.mat = mat
        self.msh = msh
        self.V0 = V0
        self.penalty = penalty
        self.vol_frac = vol_frac
        self.rho_min = 1e-3
        self.rho_max = 1.0
        self.lmbda, self.mu = mat.lmbda, mat.mu
        self.filter = ElementSensitivityFilter(msh, rmin=filter_radius, p=1.0) 
        
        self.lmbda_eff = fem.Function(V0)
        self.mu_eff = fem.Function(V0)
        self.dc_drho = fem.Function(V0)
        self.elem_vols = element_volumes(self.msh) 
        self.tot_volume = np.sum(self.elem_vols)
        
        self.design_domain_func = design_domain_func
        self.design_mask = self._create_design_mask() 
        self.non_design_density = {} 
    
    def initialize_density(self, rho: fem.Function):
        """
        Initialize density field with design domain constraints.
        
        Design region: initialized to vol_frac
        Non-design regions: initialized based on non_design_density dict
        """
        # Default: initialize design region to target volume fraction
        rho.x.array[self.design_mask] = self.vol_frac
        
        # Initialize non-design regions
        if not self.non_design_density:
            # If not specified, assume non-design regions are solid
            rho.x.array[~self.design_mask] = 1.0
        else:
            # Apply specified densities to non-design regions
            tdim = self.msh.topology.dim
            num_cells = self.msh.topology.index_map(tdim).size_local
            
            # Get element midpoints (same as in _create_design_mask)
            gdim = self.msh.geometry.dim
            midpoints = np.zeros((num_cells, gdim))
            x_dofs = self.msh.geometry.dofmap
            x_coords = self.msh.geometry.x
            
            for cell_idx in range(num_cells):
                cell_vertices = x_dofs[cell_idx]
                cell_coords = x_coords[cell_vertices]
                midpoints[cell_idx] = np.mean(cell_coords, axis=0)
            
            # Apply each region's density
            for region_func, density in self.non_design_density.items():
                region_mask = region_func(midpoints.T)
                rho.x.array[region_mask] = density
        
        rho.x.scatter_forward()
    
    @abstractmethod
    def compute_displacement(self, lmbda: fem.Function, mu: fem.Function):
        """
        Placeholder for displacement computation method.
        
        lmbda is the effective Lamé first parameter function.
        mu is the effective Lamé second parameter function.
        """
        raise NotImplementedError("Subclasses must implement compute_displacement method.")
       
    def _create_design_mask(self):
        """
        Create boolean mask indicating which elements are in the design domain.
        
        Returns:
            np.ndarray: Boolean array where True = designable, False = fixed
        """
        # Get element midpoints
        tdim = self.msh.topology.dim
        num_cells = self.msh.topology.index_map(tdim).size_local
        
        if self.design_domain_func is None:
            # No restriction - entire domain is designable
            return np.ones(num_cells, dtype=bool)
        
        # Compute midpoint of each element
        gdim = self.msh.geometry.dim
        midpoints = np.zeros((num_cells, gdim))
        
        # Get mesh geometry
        x_dofs = self.msh.geometry.dofmap
        x_coords = self.msh.geometry.x
        
        for cell_idx in range(num_cells):
            # Get vertices of this cell
            cell_vertices = x_dofs[cell_idx]
            cell_coords = x_coords[cell_vertices]
            # Compute midpoint
            midpoints[cell_idx] = np.mean(cell_coords, axis=0)
        
        # Apply design domain function
        mask = self.design_domain_func(midpoints.T)  # Shape: (num_cells,)
        return mask
    
    def set_non_design_density(self, region_func, density_value):
        """
        Set fixed density for non-design regions.
        
        Args:
            region_func: Function(x) -> bool indicating the region
            density_value: Density value to fix (e.g., 1.0 for solid, 0.001 for void)
        """
        self.non_design_density[region_func] = density_value 

    def compute_sensitivity(self, rho: fem.Function, u: fem.Function):
        """
        OPTIMIZED: Compute sensitivity using direct array operations
        """
        # Compute strain energy density directly
        rho_array = rho.x.array
        
        # Compute compliance density
        epsilon = strain(u)
        sigma  = stress_e(self.lmbda, self.mu, epsilon) 
        energy_density = ufl.inner(sigma, epsilon)  #  E_{ijkl}^0 \epsilon_{ij}   \epsilon_{kl} 
        # Assemble element-wise
        v = ufl.TestFunction(self.V0) 
        form = fem.form(energy_density * v * ufl.dx)
        energy_per_element = fem.assemble_vector(form) 
        energy_per_element.scatter_reverse(InsertMode.add)
        
        # Direct sensitivity
        rho_array = rho.x.array
        dc_drho = fem.Function(self.V0)
        dc_drho.x.array[:] = -self.penalty * (1.0 - self.rho_min) * \
                            rho_array ** (self.penalty - 1.0) * energy_per_element.array
        
        # Apply design mask (0 sensitivity outside design domain)
        dc_drho.x.array[~self.design_mask] = 0.0 
        return dc_drho
        
    def update_lame_parameters(self, rho): 
        """
        Compute Lamé parameters.
        
        Used for SIMP interpolation of material properties.
        """    
        E = self.mat.E
        nu = self.mat.nu
        rho_min = self.rho_min
        rho_max = self.rho_max
        rho_arr = rho.x.array
        E_eff = E * (rho_min + (rho_max - rho_min) * rho_arr ** self.penalty)
        self.mu_eff.x.array[:] = E_eff / (2 * (1 + nu))
        self.lmbda_eff.x.array[:] = E_eff * nu / ((1 + nu) * (1 - 2 * nu))

    def solve(self, max_iteration=100, filename="simp_result.xdmf") -> fem.Function:
        """
        Placeholder for optimization solve method.
        """
        # initialize density 
        rho = fem.Function(self.V0)
        self.initialize_density(rho) 
    
        # Report design domain statistics
        n_design = np.sum(self.design_mask)
        n_total = len(self.design_mask)
        design_volume = np.sum(self.elem_vols[self.design_mask])
        print("=" * 70)
        print(f"Design domain: {n_design}/{n_total} elements ({n_design/n_total*100:.1f}%)")
        print(f"Design volume: {design_volume:.4e} (target vol_frac: {self.vol_frac})")
        print("=" * 70)
        
        with io.XDMFFile(MPI.COMM_WORLD, filename, "w") as xdmf:
            xdmf.write_mesh(self.msh)
            xdmf.write_function(rho, 0)
            for it in range(max_iteration):
                t0 = time.time()
                self.update_lame_parameters(rho)
                u = self.compute_displacement(self.lmbda_eff, self.mu_eff)
                dc_drho = self.compute_sensitivity(rho, u)
                dc_drho = self.filter.apply_to_function(dc_drho)
                
                # Update rho using vectorized operations
                rho_new = optimization_criteria(rho, self.elem_vols, dc_drho, vol_frac=self.vol_frac, zeta=0.2, 
                                                rho_min=self.rho_min, rho_max=self.rho_max)
                
                # Compute change
                change = np.max(np.abs(rho_new.x.array - rho.x.array))
                if change < 1e-3:
                    print(f"Converged after {it+1} iterations.")
                    break
                rho.x.array[:] = rho_new.x.array[:]
                rho.x.scatter_forward()
                
                # Faster volume computation
                rho_array = rho.x.array
                
                volume_frac = np.sum(rho_array * self.elem_vols) / self.tot_volume 
                
                # Print statistics for debugging
                print(f"Iteration {it+1:3d} | Volume: {volume_frac:.4f} | "
                    f"mean density={rho.x.array.mean():.4f}"
                    f" | Change: {change:.6f}",
                    f"Time: {time.time() - t0:.2f}s"
                )
                if (it + 1) % 10 == 0:
                    xdmf.write_function(rho, it + 1)
        return rho
