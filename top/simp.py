from turtle import pen
from dolfinx import fem, mesh, io
import numpy as np
from abc import abstractmethod, ABC
import ufl 
import pyvista as pv
from mpi4py import MPI

from cellgen.utils import element_volumes
from cellgen.materials import MaterialProperty
from cellgen.mechanics import strain, stress_e
from cellgen.top import ElementSensitivityFilter
from cellgen.utils.util_functions import element_volumes


def lame_params(E: float, nu: float):
    """
    Compute Lamé parameters from Young's modulus and Poisson's ratio.
    """
    mu = E / (2 * (1 + nu))
    lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
    return lmbda, mu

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
    ):
        self.mat = mat
        self.msh = msh
        self.V0 = V0
        self.rho = fem.Function(V0)
        self.penalty = penalty
        self.vol_frac = vol_frac
        self.rho_min = 1e-3
        self.rho_max = 1.0
        self.lmbda, self.mu = mat.lmbda, mat.mu
        self.filter = ElementSensitivityFilter(msh, rmin=filter_radius, p=1.0)
        
    @abstractmethod
    def compute_displacement(self, lmbda: fem.Function, mu: fem.Function):
        """
        Placeholder for displacement computation method.
        
        lmbda is the effective Lamé first parameter function.
        mu is the effective Lamé second parameter function.
        """
        raise NotImplementedError("Subclasses must implement compute_displacement method.")
    
    def compute_sensitivity(self, rho: fem.Function, u: fem.Function):
        """
        OPTIMIZED: Compute sensitivity using direct array operations
        """
        # Compute strain energy density directly
        V = rho.function_space
        rho_array = rho.x.array
        
        # Compute compliance density
        epsilon = strain(u)
        sigma  = stress_e(self.lmbda, self.mu, epsilon) 
        c = ufl.inner(sigma, epsilon)  #  E_{ijkl}^0 \epsilon_{ij}   \epsilon_{kl} 
        c_func = fem.Function(V)
        c_form = fem.Expression(c, V.element.interpolation_points())
        c_func.interpolate(c_form)
        
        # Project to DG0
        dc_drho = fem.Function(V)
        dc_drho.x.array[:] = -self.penalty *  (1.0 - self.rho_min) * rho_array ** (self.penalty - 1.0) * c_func.x.array
        dc_drho.x.scatter_forward()
        return dc_drho
    
    def solve(self, max_iteration=100, filename="simp_result.xdmf") -> fem.Function:
        """
        Placeholder for optimization solve method.
        """
        # initialize density 
        self.rho.x.array[:] = self.vol_frac
        self.rho.x.scatter_forward()  # not necessary if the space is DG0 
        
        with io.XDMFFile(MPI.COMM_WORLD, filename, "w") as xdmf:
            xdmf.write_mesh(self.msh)
            xdmf.write_function(self.rho, 0)
            for it in range(max_iteration):
                lmbda_eff, mu_eff = effective_lame_params(
                    self.mat.E, self.mat.nu, self.rho, penalty=self.penalty,
                    rho_min=self.rho_min, rho_max=self.rho_max
                )
                u = self.compute_displacement(lmbda_eff, mu_eff)
                dc_drho = self.compute_sensitivity(self.rho, u)
                dc_drho = self.filter.apply_to_function(dc_drho)
                
                # Update rho using vectorized operations
                rho_new = optimization_criteria(self.rho, dc_drho, vol_frac=self.vol_frac, zeta=0.2, 
                                                rho_min=self.rho_min, rho_max=self.rho_max)
                
                # Compute change
                change = np.max(np.abs(rho_new.x.array - self.rho.x.array))
                if change < 1e-3:
                    print(f"Converged after {it+1} iterations.")
                    break
                self.rho.x.array[:] = rho_new.x.array[:]
                self.rho.x.scatter_forward()
                
                # Faster volume computation
                rho_array = self.rho.x.array
                V_array = element_volumes(self.msh)
                volume_frac = np.sum(rho_array * V_array) / np.sum(V_array) 
                
                # Print statistics for debugging
                print(f"Iteration {it+1:3d} | Volume: {volume_frac:.4f} | "
                    f"mean density={self.rho.x.array.mean():.4f}"
                    f" | Change: {change:.6f}"
                )
                xdmf.write_function(self.rho, it + 1)
            
        return self.rho