from re import S
from turtle import pen
from dolfinx import fem, mesh, io
import numpy as np
from abc import abstractmethod, ABC
import ufl 
import pyvista as pv
from dolfinx.la import InsertMode
from mpi4py import MPI
import time
from typing import Callable

from cellgen.optim import optimization_criteria, MMAProblem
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

def mnd(rho, rho_min=1e-3, rho_max=1.0):
    # MND (Mean Non-discreteness) - measures deviation from 0/1
    rho_norm = (rho.x.array - rho_min) / (rho_max - rho_min)
    return np.mean(4 * rho_norm * (1 - rho_norm))  # 0=B&W, 1=fully gray

def gsr(
    rho: fem.Function,
    design_mask: np.ndarray | None = None,
    rho_min: float=1e-3,
    rho_max: float=1.0,
    eps: float=0.05,
) -> float:
    """
    GSR(Gray scale ratio) for the current density field.

    :param rho: current density field.
    :param design_mask: Boolean array where True indicates designable elements. If None, all elements are considered designable.
    :param rho_min: minimum density value (void).
    :param rho_max: maximum density value (solid).
    :param eps: epsilon parameter.
    :return: gray scale ratio, a value between 0 and 1 where
             0 indicates a fully black-and-white design and values closer to 1 indicate more gray areas.
    """
    eps_frac = eps * (rho_max - rho_min)   # relative epsilon we use
    if design_mask is not None:
        rho_array = rho.x.array[design_mask]
    else:
        rho_array = rho.x.array[:]
    gray_ratio = (rho_array > rho_min + eps_frac) & (rho_array < rho_max - eps_frac)
    return float(np.mean(gray_ratio))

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
        backend: str="oc",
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
        
        design_mask = self.create_design_domain_mask()  
        self.design_mask = design_mask if design_mask is not None else np.ones(len(self.elem_vols), dtype=bool)
        self.backend = backend
        
    @abstractmethod
    def compute_displacement(self, lmbda: fem.Function, mu: fem.Function):
        """
        Placeholder for displacement computation method.
        
        lmbda is the effective Lamé first parameter function.
        mu is the effective Lamé second parameter function.
        """
        raise NotImplementedError("Subclasses must implement compute_displacement method.")
    
    @abstractmethod
    def create_design_domain_mask(self) -> np.ndarray | None:
        """
        Create a boolean mask for design domain elements.
        
        Returns:
            np.ndarray: Boolean array where True indicates designable elements.
            1 : Elements are designable (no mask)
            0 : Elements are designable (fully fixed)
        """
        raise NotImplementedError("Subclasses must implement create_design_domain_mask method.")
        
    def initialize_density(self, rho: fem.Function):
        """
        initialize design region to target volume fraction
        
        Design region: initialized to vol_frac
        Non-design regions: initialized based on non_design_density dict
        """
        design_domain = np.ones_like(self.elem_vols, dtype=bool) \
            if self.design_mask is None \
            else self.design_mask 
        rho.x.array[design_domain] = self.vol_frac  # Initialize design region to target volume fraction 
        rho.x.array[~design_domain] = self.rho_max  # Non-design region set to solid material 
        rho.x.scatter_forward()
        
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
        
        # Compute sensitivity dc/drho
        dc_drho = fem.Function(self.V0)
        dc_drho.x.array[:] = -self.penalty * (1.0 - self.rho_min) * \
                            rho_array ** (self.penalty - 1.0) * energy_per_element.array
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
    
    def _select_optimization_backend(
        self,
        rho: fem.Function,
        zeta: float=0.2
        ) -> fem.Function:
        """
        Select optimization backend and compute updated density field.
        
        rho : Current density field 
        u : Displacement field under current density 
        design: Boolean mask for design region 
        """
        if self.backend == "oc":
            # Apply filter with design mask
            u = self.compute_displacement(self.lmbda_eff, self.mu_eff)
            dc_drho = self.compute_sensitivity(rho, u)
            dc_drho = self.filter.apply_to_function(dc_drho, design_mask=self.design_mask) 
            rho_new, _ = optimization_criteria(
                rho, self.elem_vols, dc_drho, 
                vol_frac=self.vol_frac,
                design_mask=design,  # <- CRITICAL: pass the mask
                zeta=zeta,
                rho_min=self.rho_min, 
                rho_max=self.rho_max, 
                method="bisection"
            )
            return rho_new 
        elif self.backend == "mma": 
            # define MMA optimization problem 
            design = self.design_mask
            rho_new = fem.Function(self.V0)
            rho_array = rho.x.array[design]
            rho_min = np.maximum(np.ones_like(rho_array) * self.rho_min, rho_array * (1 - zeta)) 
            rho_max = np.minimum(np.ones_like(rho_array) * self.rho_max, rho_array * (1 + zeta))
            
            def volume_constraint(x: np.ndarray) -> float:
                design_region = design
                current_volume = np.sum(x * self.elem_vols[design_region])
                return current_volume / (self.vol_frac * self.tot_volume) - 1.0
            
            class TopoMMAProblem(MMAProblem):
                # first is placeholder for "self"
                def objective_function(mma, x: np.ndarray) -> float:
                    """
                    Objective function for topology optimization using MMA.
                    
                    Just use the compliance as the objective, which is the integral of the strain energy density.
                    
                    Here, we assume a compliance minimization problem.
                    """
                    u = self.compute_displacement(lmbda, mu)  # Compute displacement field for current density
                    epsilon = strain(u)
                    sigma = stress_e(lmbda, mu, epsilon)
                    energy_density = ufl.inner(sigma, epsilon)
                    # Assemble total compliance
                    v = ufl.TestFunction(self.V0)
                    form = fem.form(energy_density * v * ufl.dx)
                    total_compliance = fem.assemble_scalar(form)
                    return total_compliance
                
                def objective_function_derivative(mma, x: np.ndarray) -> np.ndarray:
                    """
                    override objective function derivative to compute sensitivity dc/drho for MMA optimization.
                    """
                    # Update rho function with current design variables
                    lmbda, mu = effective_lame_params(
                        self.mat.E, self.mat.nu, x, self.penalty, self.rho_min, self.rho_max
                    )
                    u = self.compute_displacement(lmbda, mu)  # Compute displacement field for current density
                    return self.compute_sensitivity(
                        x, u
                    )
            
            problem = TopoMMAProblem(mat=self.mat, 
                                     V0=self.V0, 
                                     design=design,
                                     x_min=rho_min, 
                                     x_max=rho_max,
                                     compute_displacement=self.compute_displacement,
                                     penalty=self.penalty) 
            problem.add_constraint(volume_constraint, target=self.vol_frac)
            rho_new.x.array[design] = problem.solve(rho_array)
            rho_new.x.array[~design] = self.rho_max  # Non-design region remains unchanged
            rho_new.x.scatter_forward()
            return rho_new
        else : 
            raise ValueError(f"Unknown optimization backend: {self.backend}, use 'oc' or 'mma'.")
        
    def solve(self, max_iteration=100, filename="simp_result.xdmf") -> fem.Function:
        """
        Solve optimization with design domain constraints.
        """
        # initialize density 
        rho = fem.Function(self.V0)
        self.initialize_density(rho) 
    
        # Report design domain statistics
        design = self.design_mask if self.design_mask is not None else np.ones(len(self.elem_vols), dtype=bool)
        n_design = np.sum(design)
        n_total = len(design)
        design_volume = np.sum(self.elem_vols[design])
        
        # start optimization 
        with io.XDMFFile(MPI.COMM_WORLD, filename, "w") as xdmf:
            xdmf.write_mesh(self.msh)
            xdmf.write_function(rho, 0)
            for it in range(max_iteration):
                t0 = time.time()
                self.update_lame_parameters(rho)
                rho_new = self._select_optimization_backend(
                    rho, design, zeta=0.2
                )
                # Compute change only in design region
                change = np.max(np.abs(rho_new.x.array[design] - rho.x.array[design]))
                if change < 1e-3:
                    print(f"Converged after {it+1} iterations.")
                    break
                rho.x.array[:] = rho_new.x.array[:]
                rho.x.scatter_forward()
                
                # FIX 8: Volume computation in design region only
                rho_array = rho.x.array
                volume_frac = np.sum(rho_array[design] * self.elem_vols[design]) / \
                             np.sum(self.elem_vols[design])
                
                # Print statistics for debugging
                print(f"Iter {it+1:3d} | Vol(design): {volume_frac:.4f} | "
                      f"GSR: {gsr(rho, design_mask=design):.4f} | "
                      f"MND: {mnd(rho, rho_min=self.rho_min, rho_max=self.rho_max):.4f} | "
                      f"rho_mean(design): {rho.x.array[design].mean():.4f} | "
                      f"Change: {change:.6f} | Time: {time.time() - t0:.2f}s")
                
                if (it + 1) % 10 == 0:
                    xdmf.write_function(rho, it + 1)
        return rho
