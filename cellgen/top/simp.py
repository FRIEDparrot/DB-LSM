from typing import Any

from dolfinx import fem, mesh, io
import numpy as np
from abc import abstractmethod, ABC
import ufl
from mpi4py import MPI
import time

from nullspace_optimizer import EuclideanOptimizable, nlspace_solve
from tqdm import tqdm

from cellgen.optim import optimization_criteria
from cellgen.utils import element_volumes
from cellgen.materials import MaterialProperty
from cellgen.mechanics import strain, stress_e
from cellgen.filters.elem_sens_filters import ElementSensitivityFilter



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
    rho_array = rho.x.array[design_mask] if design_mask is not None else rho.x.array[:]
    gray_ratio = (rho_array > rho_min + eps_frac) & (rho_array < rho_max - eps_frac)
    return float(np.mean(gray_ratio))

class SIMPOptimProblem(ABC):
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
        
        # Pre-compute penalty constants for sensitivity computation
        self.penalty_factor = -self.penalty * (1.0 - self.rho_min)
        self.penalty_exp = self.penalty - 1.0
        self.backend = backend
        
    @abstractmethod
    def compute_displacement(self, lmbda: Any, mu: Any):
        """
        Placeholder for displacement computation method.
        
        lmbda is the effective Lamé first parameter function.
        mu is the effective Lamé second parameter function.
        """
        raise NotImplementedError("Subclasses must implement compute_displacement method.")

    def initialize_density(self) -> tuple[fem.Function, None]:
        """
        initialize density and design domain
        
        Design region: initialized to vol_frac
        Non-design regions: initialized based on non_design_density dict
        """
        rho = fem.Function(self.V0)
        design_domain = np.ones_like(self.elem_vols, dtype=bool) # By default, all elements are designable
        rho.x.array[design_domain] = self.vol_frac  # Initialize design region to target volume fraction 
        rho.x.array[~design_domain] = self.rho_max  # Non-design region set to solid material 
        rho.x.scatter_forward()
        return rho, None

    def compute_sensitivity(self, rho: fem.Function, u: fem.Function):
        """
        OPTIMIZED: Compute sensitivity using direct array operations
        """
        # Compute strain energy density directly
        rho_array = rho.x.array
        
        # Compute compliance density
        epsilon = strain(u)
        sigma  = stress_e(self.mu, self.lmbda, epsilon)
        energy_density = ufl.inner(sigma, epsilon)  #  E_{ijkl}^0 \epsilon_{ij}   \epsilon_{kl} 
        # Assemble element-wise
        v = ufl.TestFunction(self.V0) 
        form = fem.form(energy_density * v * ufl.dx)
        energy_per_element = fem.assemble_vector(form) 
        # REMOVED: scatter_reverse() - not needed since we use array directly

        # Compute sensitivity dc/drho using pre-computed constants
        dc_drho = fem.Function(self.V0)
        dc_drho.x.array[:] = self.penalty_factor * rho_array ** self.penalty_exp * energy_per_element.array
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
        design: np.ndarray,
        zeta: float=0.2
        ) -> fem.Function:
        """
        Select optimization backend and compute updated density field.
        
        rho : Current density field 
        u : Displacement field under current density 
        design: Boolean mask for design region 
        """
        if self.backend != "oc":
            raise ValueError(f"Unknown optimization backend: {self.backend}, use 'oc' or 'mma'.")
        # Apply filter with design mask
        u = self.compute_displacement(self.lmbda_eff, self.mu_eff)
        dc_drho = self.compute_sensitivity(rho, u)
        dc_drho = self.filter.apply_to_function(dc_drho, design_mask=design)
        rho_new, _ = optimization_criteria(
            rho, self.elem_vols, dc_drho,
            vol_frac=self.vol_frac,
            design_mask=design,  # <- CRITICAL: pass the mask
            zeta=zeta,
            rho_min=self.rho_min,
            rho_max=self.rho_max,
            method="asymptotic"
        )
        return rho_new
        
    def solve(self, max_iteration=100, filename="simp_result.xdmf") -> fem.Function:
        """
        Solve optimization with design domain constraints.
        """
        # initialize density
        rho, design_mask = self.initialize_density()
        design = design_mask if design_mask is not None else np.ones(len(self.elem_vols), dtype=bool)

        # Pre-compute constant volume for design region
        design_volume_total = np.sum(self.elem_vols[design])

        # start optimization
        with io.XDMFFile(MPI.COMM_WORLD, filename, "w") as xdmf:
            xdmf.write_mesh(self.msh)
            xdmf.write_function(rho, 0)

            # Use tqdm progress bar
            pbar = tqdm(range(max_iteration), desc="Optimization", ncols=100)
            for it in pbar:
                t0 = time.time()
                self.update_lame_parameters(rho)
                rho_new = self._select_optimization_backend(
                    rho, design, zeta=0.2
                )
                # Compute change only in design region
                change = np.max(np.abs(rho_new.x.array[design] - rho.x.array[design]))
                if change < 1e-3:
                    pbar.close()
                    print(f"\nSolution Converged after {it+1} iterations.")
                    break
                rho.x.array[:] = rho_new.x.array[:]
                # REMOVED: scatter_forward() - only needed when writing output

                # Compute volume fraction (cheap operation)
                rho_array = rho.x.array
                volume_frac = np.sum(rho_array[design] * self.elem_vols[design]) / design_volume_total

                # Compute expensive metrics every 5 iterations
                if (it + 1) % 5 == 0:
                    mnd_val = mnd(rho, rho_min=self.rho_min, rho_max=self.rho_max)
                    rho_mean = rho_array[design].mean()
                    iter_time = time.time() - t0
                    pbar.set_postfix({
                        'Vol': f'{volume_frac:.3f}',
                        'MND': f'{mnd_val:.3f}',
                        'ρ_mean': f'{rho_mean:.3f}',
                        'Δ': f'{change:.1e}',
                        't': f'{iter_time:.2f}s'
                    })
                else:
                    # Light update without expensive metrics
                    iter_time = time.time() - t0
                    pbar.set_postfix({
                        'Vol': f'{volume_frac:.3f}',
                        'Δ': f'{change:.1e}',
                        't': f'{iter_time:.2f}s'
                    })

                if (it + 1) % 1 == 0:
                    rho.x.scatter_forward()  # Only scatter when writing to file
                    xdmf.write_function(rho, it + 1)

            pbar.close()
        return rho

    def nlspace_solve(self, max_iteration=100, filename="simp_result_nlspace.xdmf"):
        r"""
        Solve the SIMP topology optimization problem using the nullspace optimizer.
        
        Problem posed to the nullspace solver
        --------------------------------------
        - Objective  J(x) = global compliance  Σ_e E_eff(\rho_e) · ∫_e \sigma:\epsilon dΩ
        - Equality   G(x) = \sum_e \rho_e v_e / V_design - vol_frac = 0
        - Box bounds  \rho_min ≤ x_e ≤ \rho_max   (enforced in ``retract``)

        Returns
        -------
        rho : fem.Function
            Optimised density field on the full mesh.
        """
        rho, design_mask = self.initialize_density()
        rho_array = rho.x.array[:]
        parent = self
        design: np.ndarray = (
            design_mask
            if design_mask is not None
            else np.ones(len(parent.elem_vols), dtype=bool)
        )

        # all arithmetic inside TopoOptimizer uses these
        vols_design: np.ndarray = parent.elem_vols[design].copy()  # (n_design,)
        vol_total: float = float(vols_design.sum()) 
        
        # Open XDMF here so accept() can close over it
        xdmf = io.XDMFFile(MPI.COMM_WORLD, filename, "w")
        xdmf.write_mesh(parent.msh)
        rho.x.scatter_forward()
        
        class TopoOptimizer(EuclideanOptimizable):
            def __init__(self):
                self.rho_func=fem.Function(parent.V0)
                self._cached_x = None
                self._energy_vec = None

            def x0(self):
                return rho_array

            def compute_energy_density(self, x):
                # Only recompute if x changed
                if not np.array_equal(x, self._cached_x):
                    self.rho_func.x.array[:] = x
                    parent.update_lame_parameters(self.rho_func)
                    u = parent.compute_displacement(parent.lmbda_eff, parent.mu_eff)
                    epsilon = strain(u)
                    sigma = stress_e(parent.mu, parent.lmbda, epsilon)
                    v = ufl.TestFunction(parent.V0)
                    form = fem.form(ufl.inner(sigma, epsilon) * v * ufl.dx)
                    self._energy_vec = fem.assemble_vector(form).array.copy()  # (n_elem,)
                    self._cached_x = x.copy()
                return self._energy_vec

            def J(self, x):
                return float(self.compute_energy_density(x).sum())

            def dJ(self, x):
                """
                Compute dJ/drho (return 1D array)
                :param x:
                :return:
                """
                energy_vec = self.compute_energy_density(x)  # free — already cached
                dc_all = parent.penalty_factor * x ** parent.penalty_exp * energy_vec
                dc_fn = fem.Function(parent.V0)
                dc_fn.x.array[:] = dc_all
                dc_fn = parent.filter.apply_to_function(dc_fn, design_mask=design)
                return dc_fn.x.array[design].copy()

            def G(self, x):
                return [float(np.dot(x, vols_design)) / vol_total - parent.vol_frac]

            def dG(self, x):
                """
                Return the 1D array
                :param x:
                :return:
                """
                return (vols_design / vol_total).reshape(-1)

            def retract(self, x, dx):
                x_new = x + dx
                np.clip(x_new, parent.rho_min, parent.rho_max, out=x_new)
                return x_new

            def accept(self, params, results):
                x  = results["x"][-1]
                it = results["it"][-1]
                # Sync back into the shared fem.Function
                rho.x.array[design]  = x
                rho.x.array[~design] = parent.rho_max
                rho.x.scatter_forward()
                xdmf.write_function(rho, it)   # it is the timestep
        try:
            optimizer = TopoOptimizer()
            result = nlspace_solve(
                optimizer, params={
                "dt":                      0.5,
                "alphaJ":                  1.0,
                "alphaC":                  1.0,
                "maxit":                   max_iteration,
                "maxtrials":               3,
                "itnormalisation":         30,
                "normalize_tol":           -1,
                "save_only_N_iterations":  1,
                "save_only_Q_constraints": 5,
                "qp_solver":               "qpalm",
                "tol_qp":                  1e-9,
                "show_progress_qp":        0,
                "tol_finite_diff":         1e8,   # disable built-in FD check
            })
        finally:
            xdmf.close()

        rho_arr_sol = result['x'][-1]
        rho.x.array[design]  = rho_arr_sol
        rho.x.array[~design] = parent.rho_max
        rho.x.scatter_forward()
        return rho