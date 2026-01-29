from abc import abstractmethod, ABC
import warnings
from dolfinx import mesh, fem, io, plot
from streamlit import progress
import ufl 
from typing import List, Tuple, Callable
from dolfinx.fem import (
    assemble_scalar,
)
from dolfinx.fem.petsc import (
    LinearProblem,
)
from dataclasses import dataclass, field
from tqdm import tqdm
import numpy as np
import os 
import pyvista as pv
import csv
import matplotlib.pyplot as plt

from cellgen.materials import MaterialProperty
from cellgen.mechanics import (
    strain, effective_stress_phi, effective_strain_energy
)
from cellgen.sdf import reinitialize_level_set, HelmholtzFilter
from cellgen.top.filters import ElementSensitivityFilter
from cellgen.plot.save_files import save_expr_to_file, save_function_to_file
from cellgen.utils import (
    dirac_delta_cp,
    volume_fraction,
    min_mesh_size,
)

"""
Level set Topology Optimization Solver Module
"""
def use_material_params(func):
    """
    Just a marker decorator to indicate using material settings.
    
    Functions decorated with this will use material properties defined in MaterialProperty,
        and can be overridden by user-defined parameters.
    """
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper

@dataclass
class LevelSetConfig:
    """Configuration parameters for level set topology optimization.
    """
    target_volume: float = field(
        default=0.5, 
        metadata={"doc": "Target volume fraction for the optimization."}
    )  # target volume fraction
    max_iterations: int = field(
        default=200, 
        metadata={"doc": "Maximum number of optimization iterations."}
    )
    tol: float = field(
        default=1e-5, 
        metadata={"doc": "Tolerance for convergence."}
    )
    volume_penalty: float = field(
        default=100.0,
        metadata={"doc": "Volume punishment parameter for level set update."}
    )
    apply_helmholtz_filter: bool = field(
        # helmholtz filter implemented from https://doi.org/10.1007/s00158-024-03870-3 
        # this might have bad effect on the result quality, use with caution.
        default=False,
        metadata={"doc": "If True, use Helmholtz filter for level set function smoothing."}
    )
    helmholtz_filter_alpha: float = field(
        default=0.01,
        metadata={"doc": "Helmholtz filter parameter alpha (only used if use_helmholtz_filter=True)."}
    )
    helmholtz_apply_times: int = field(
        default=1,
        metadata={"doc": "Number of times to apply Helmholtz filter per iteration."}
    )
    apply_sensitivity_filter: bool = field(
        # sensitivity filter from  https://doi.org/10.1007/s00158-014-1194-8
        # use weight function : e = \frac{ (d_{\max} - d)^{2}}{\sum_{i} (d_{\max} - d_{i})^{2}} 
        default=False,
        metadata={"doc": "If True, use Helmholtz filter for sensitivity field smoothing."}
    )
    sensitivity_filter_radius: float = field(
        # this defines the factor, it multiple the h_min automatically in code for filter
        default=1.0,
        metadata={"doc": "Filter radius factor for sensitivity filter (only used if use_sensitivity_filter=True)."}
    )
    sensitivity_filter_p : float = field(
        default=2.0,
        metadata={"doc": "Exponent p for sensitivity filter weight function."}
    )
    result_dir: str = field(
        default="level_set_optim_results",
        metadata={"doc": "Path to save optimization results."}
    )
    save_all_iterations: bool = field(
        default=True,
        metadata={"doc": "If True, save results for all iterations. If False, only save the last iteration."}
    )
    mu_lsm: float = field(
        default=1.0,
        metadata={"doc": "Regularization parameter mu for level set method for calculation of V_n."}
    )
    velocity_factor: float = field(
        default=1.0,
        metadata={"doc": "Factor to scale the dt on V_n."}
    )
    save_frequency: int = field(
        default=20,
        metadata={"doc": "Save results every N iterations (only used if save_all_iterations=True)."}
    )
    ksp_type: str = field(
        default="cg",
        metadata={"doc": "KSP solver type for linear problems."}
    )
    pc_type: str = field(
        default="ilu",
        metadata={"doc": "Preconditioner type for linear problems."}
    )
    

class LevelSetOptimProblem(ABC):
    """
    Abstract base class for level set topology optimization problems.
    
    This class provides the framework for solving topology optimization problems
    using the level set method.  Subclasses must implement problem-specific
    methods for computing structural displacement and shape sensitivity.
    
    Global Attributes
    ----------
    config : LevelSetConfig
        Configuration parameters for the optimization solver. 
    mat : MaterialProperty
        Material properties (Young's modulus, Poisson's ratio, etc.).
    msh : mesh.Mesh
        The computational domain mesh.
    sdf : fem.Function
        Initial signed distance function representing the level set
        (including initial holes/voids).
    V0 : fem.FunctionSpace
        Scalar function space (P1 Lagrange) for level set function φ,
        velocity field V_n, and other scalar fields.
    V1 : fem.FunctionSpace
        Vector function space (P1 Lagrange) for displacement field u
        and other vector fields.  Dimension matches mesh topology dimension.
    phi : fem.Function, optional
        Current level set function (initialized during solve).
    h_min : float, optional
        Minimum mesh size (computed during initialization).
    Delta : float, optional
        Smoothing parameter for Heaviside and Dirac delta functions
        (typically Delta = delta_multiplier * h_min).
    
    Examples
    --------
    Define a custom topology optimization problem:
    
    >>> class MyProblem(LevelSetOptimProblem):
    ...     def create_sdf(self):
    ...         # Create initial signed distance function here
    ...         return sdf
    ...     def compute_structural_displacement(self, phi):
    ...         # Solve your structural problem here
    ...         u = self.solve_elasticity(phi, Delta)
    ...         return u
    """
    
    def __init__(self,
                 mat: MaterialProperty,
                 msh: mesh.Mesh,
                 V0: fem.FunctionSpace,
                 fixed_dofs:List[int]=None,
                 config: LevelSetConfig=LevelSetConfig(),
        ):
        self.config = config
        self.mat = mat
        self.msh = msh
        self.V0 = V0   # V0 for scalar fields, V1 for vector fields (but we dont use V1 here)
        self.sdf = self.create_sdf()
        self.h_min = min_mesh_size(msh)
        self.phi = level_set_from_sdf(self.sdf, phi_value=0.0) 
        self._fixed_dofs = fixed_dofs   # fixed dofs for level set (on V0)
        self._Delta = 1.0 * self.h_min  # smoothing parameter for dirac delta and heaviside functions 
        self.result_dir = config.result_dir
        
        if config.apply_helmholtz_filter:
            self.helmholtz_filter = HelmholtzFilter(
                alpha=config.helmholtz_filter_alpha
            )
        else:
            self.helmholtz_filter = None
        
        if config.apply_sensitivity_filter:
            self.sensitivity_filter = ElementSensitivityFilter(
                msh, 
                filter_radius=config.sensitivity_filter_radius * self.h_min,
                p=config.sensitivity_filter_p,
            )
        else:
            self.sensitivity_filter = None
        
    @abstractmethod
    def create_sdf(self) -> fem.Function:
        r"""
        Create the initial signed distance function representing the level set.
        This defines the optimization region and also the intial geometry on the sdf region.
        
        This method should be implemented by subclasses to define the initial geometry.
        
        :return: Signed distance function sdf.
        """
        raise NotImplementedError(
            "Method to create signed distance function should be implemented by subclasses."
        )
    
    @abstractmethod
    def compute_structural_displacement(
        self, 
        phi: fem.Function,
        *args, **kwargs,
    ) -> fem.Function:
        r"""
        Compute the structural displacement field for given level set function.
        
        :param phi: Current function phi (> 0 for material)
        :return: Structural displacement field u.
        """
        raise NotImplementedError(
            "Method to compute structural displacement should be implemented by subclasses."
        )
    
    @use_material_params
    def compute_shape_sensitivity( 
        self,
        u: fem.Function,
        phi: fem.Function
    ) :
        r"""
        Compute the shape sensitivity for level set update.
        
        .. math::
            \beta(x) = - \sigma(u) : \epsilon(u)
        
        Override this method in subclasses if not use default sensitivity computation.
        
        :param u: Structural displacement field.
        :param phi: Current level set function.
        :return: Normal velocity field V_n for level set update.
        """
        epsilon_u = strain(u)
        mu, lmbda = self.mat.mu, self.mat.lmbda
        sigma_u = effective_stress_phi(mu, lmbda, u, phi)
        beta = -ufl.inner(sigma_u, epsilon_u)
        return beta
    
    def compute_velocity_function(
        self, 
        phi: fem.Function,
        beta: fem.Function,
    ) -> fem.Function:
        r"""
        Compute the normal velocity field V_n for level set update.
        
        ..math::
            V_{n}(x) = - \mu^{-2} \lambda_{lsm} + \beta(x)
        
        or in weak form:
        ..math::
            \int \mu^{2} V_{n} \Psi(x) d \Omega 
            = \int - (\beta + \lambda) \delta (\Phi) \Psi d \Omega 

        :return: Normal velocity field V_n.
        """
        cfg = self.config
        mu_lsm = fem.Constant(self.msh, cfg.mu_lsm)   # regularization parameter for level set method
        
        V_n = ufl.TrialFunction(self.V0)
        psi = ufl.TestFunction(self.V0)
        grad_phi = ufl.grad(phi)
        nom_grad_phi = ufl.sqrt(ufl.inner(grad_phi, grad_phi) + 1e-8) 
        delta_phi = dirac_delta_cp(phi, self._Delta)
        
        lmbda_lsm_num = assemble_scalar(fem.form((1.0 / mu_lsm**2) * beta * delta_phi * nom_grad_phi * ufl.dx))
        lmbda_lsm_den = assemble_scalar(fem.form((1.0  / mu_lsm**2) * delta_phi * nom_grad_phi * ufl.dx))
        lmbda_lsm = - lmbda_lsm_num / (lmbda_lsm_den + 1e-8)  # calculate lmbda
        
        vol_frac = volume_fraction(self.msh, phi) 
        lmbda_lsm = lmbda_lsm + cfg.volume_penalty * (vol_frac - cfg.target_volume)
        
        if vol_frac < cfg.target_volume:
            lmbda_lsm = 0.0 # ufl.max_value(lmbda_lsm, 0.0)
        
        a = ufl.inner(mu_lsm ** 2 * V_n, psi) * ufl.dx
        L = - ufl.inner((beta + lmbda_lsm) * dirac_delta_cp(phi, self._Delta), psi) * ufl.dx
        
        bcs = [fem.dirichletbc(0.0, self._fixed_dofs, self.V0)] if self._fixed_dofs is not None else []
        problem = LinearProblem(
            a, L, bcs=bcs,
            petsc_options={"ksp_type": cfg.ksp_type, "pc_type": cfg.pc_type}
        )
        V_n = problem.solve()
        return V_n
        
    def _initlialize_solver(self):
        """
        automatically called before solving the equations. 
        """ 
        # set up result directory
        result_dir = self.config.result_dir
        if result_dir is not None:
            if not os.path.exists(result_dir):
                os.makedirs(result_dir)
        # plot a figure of initial level set
        save_function_to_file(
            self.phi, 
            os.path.join(self.result_dir, "initial_level_set.xdmf"), 
            "initial_level_set"
        )
        
    def solve(self):
        r"""
        Solve the level set topology optimization problem.
        
        This method should be implemented by subclasses to define the optimization loop.
        """
        cfg = self.config
        self._initlialize_solver()
        progress_bar = tqdm(total=cfg.max_iterations, desc="LS iteration")
        
        # construct phi from self.phi (self.phi is only used for initialization)
        phi = reinitialize_level_set(self.phi) 
        xdmf = io.XDMFFile(
            self.msh.comm, 
            os.path.join(self.result_dir, "level_set_optimization_results.xdmf"), 
            "w"
        )
        xdmf.write_mesh(self.msh)
        
        self.history = {
            "iter": [],
            "volume": [],
            "energy": [],
            "gamma": []
        }
        self.log_file = open(os.path.join(self.result_dir, "convergence.csv"), "w", newline="")
        self.logger = csv.writer(self.log_file)
        self.logger.writerow(["iter", "volume_fraction", "strain_energy", "gamma"])
                
        for iter in range(cfg.max_iterations):
            # 1. Compute structural displacement
            u = self.compute_structural_displacement(phi)
            
            # 2. Compute sensitivity field
            beta = self.compute_shape_sensitivity(u, phi)
            
            if self.sensitivity_filter is not None:
                # convert to a function and apply filter
                beta_func = fem.Function(self.V0)
                beta_func.interpolate(fem.Expression(beta, self.V0.element.interpolation_points())) 
                beta = self.sensitivity_filter.apply_to_function(beta_func)

            # 3. Compute normal velocity field 
            V_n = self.compute_velocity_function(phi, beta)
            V_max = np.max(np.abs(V_n.x.array))
            
            # 4. compute dt by CFL condition 
            dt = self.h_min /(1.0 * V_max + 1e-8) * cfg.velocity_factor
            
            # 5. Update level set function
            phi_new = update_level_set(
                phi, V_n, w=0.0, g=None, fixed_dofs=self._fixed_dofs, dt=dt
            )
            # apply helmholtz filter smoothing
            if self.helmholtz_filter is not None:
                for _ in range(cfg.helmholtz_apply_times):
                    phi_new = self.helmholtz_filter.apply(phi_new, hmin=self.h_min)
            phi_reinit = reinitialize_level_set(phi_new)
            phi.x.array[:] = phi_reinit.x.array[:]
            
            # 6. Check convergence
            Gamma = self._check_convergence(phi, self._Delta, V_n)
            self.post_processing(xdmf, progress_bar, phi, u, iter, Gamma)
            if Gamma < cfg.tol:
                print("Convergence achieved.")
                break
        xdmf.close()
        
    @use_material_params
    def post_processing(self, 
                        xdmf, 
                        progress_bar,
                        phi:fem.Function, 
                        u:fem.Function, 
                        iter:int, gamma:float):
        r"""
        Post-processing after each optimization iteration.
        
        Users can override this method to add custom plotting, analysis, or additional fields.
        All results are saved to a single XDMF file with time steps.
        
        :param xdmf: Open XDMF file handle for writing.
        :param phi: Current level set function.
        :param u: Current structural displacement field.
        :param iter: Current iteration number.
        
        Example override:
        ----------------
        def post_processing(self, xdmf, phi, u, iter):
            # Compute additional fields
            stress_field = self.compute_stress(u, phi)
            
            # Write to file
            phi.name = "level_set"
            u.name = "displacement"
            stress_field.name = "von_mises_stress"
            
            xdmf.write_function(phi, iter)
            xdmf.write_function(u, iter)
            xdmf.write_function(stress_field, iter)
            
            # Optional: Create plots
            if iter % 10 == 0:
                self.plot_results(phi, u, iter)
        """
        # Example: Save level set function and displacement to XDMF files
        phi.name = "level_set"
        u.name = "displacement"
        xdmf.write_function(phi, iter)
        xdmf.write_function(u, iter)

        volume_frac = volume_fraction(self.msh, phi)
        strain_energy = assemble_scalar(
            fem.form(effective_strain_energy(self.mat.mu, self.mat.lmbda, phi, u, u))
        )
        if strain_energy < 1e-12:
            self.handle_zero_energy(phi, u, iter) 
        
        # ---- store history ----
        self.history["iter"].append(iter)
        self.history["volume"].append(volume_frac)
        self.history["energy"].append(strain_energy)
        self.history["gamma"].append(gamma)

        # ---- write CSV log ----
        self.logger.writerow([iter, volume_frac, strain_energy, gamma])
        self.log_file.flush()

        # ---- save PNG snapshot every N steps ----
        if iter % self.config.save_frequency == 0:
            topology, cell_types, geometry = plot.vtk_mesh(self.msh)
            grid = pv.UnstructuredGrid(topology, cell_types, geometry) 
            grid["phi"] = phi.x.array.real
            
            plotter = pv.Plotter(off_screen=True)
            plotter.add_mesh(grid.contour([0.0]), color="white")
            plotter.view_xy()
            plotter.set_background("black")
            plotter.screenshot(os.path.join(self.result_dir, f"iter_{iter:04d}.png"))
            plotter.close()

        # ---- update live plot of convergence ----
        if iter > 0 and iter % self.config.save_frequency == 0:
            plt.figure(figsize=(8, 4))
            plt.subplot(1, 2, 1)
            plt.plot(self.history["iter"], self.history["volume"], label="Volume")
            plt.axhline(self.config.target_volume, ls="--")
            plt.xlabel("Iteration"); plt.ylabel("Volume fraction")

            plt.subplot(1, 2, 2)
            plt.plot(self.history["iter"], self.history["energy"], label="Energy")
            plt.xlabel("Iteration"); plt.ylabel("Strain energy")

            plt.tight_layout()
            plt.savefig(os.path.join(self.result_dir, "convergence.png"))
            plt.close()
        
        progress_bar.set_postfix({
            "Volume": f"{volume_frac:.4f}",
            "Energy": f"{strain_energy:.4e}",
            "Gamma": f"{gamma:.2e}"
        })
        progress_bar.update(1)
        
    @staticmethod
    def _check_convergence(phi: fem.Function, Delta, V_n):
        r"""
        Check convergence of the level set function update.
        
        :param phi_old: Previous level set function.
        :param phi_new: Updated level set function.
        :param tol: Tolerance for convergence.
        :return: Boolean indicating convergence.
        """
        V_n_abs = ufl.sqrt(V_n ** 2)
        nom_grad_phi = ufl.sqrt(ufl.inner(ufl.grad(phi), ufl.grad(phi)) + 1e-8) 
        delta_phi = dirac_delta_cp(phi, Delta)
        rel_change_expr = V_n_abs * delta_phi * nom_grad_phi * ufl.dx
        Gamma = assemble_scalar(fem.form(rel_change_expr))
        return Gamma
    
    def handle_zero_energy(self, phi:fem.Function, u:fem.Function, iter:int):
        """
        Error handling for zero strain energy.
        Checks displacement, stiffness matrix contribution, and load vector contribution.
        Saves a binary structure visualization for debugging.
        """
        from dolfinx.fem import form, assemble_scalar
        from ufl import inner, dx
        from cellgen.utils import heaviside_cp
        
        # Check if displacement is zero
        u_norm = np.linalg.norm(u.x.array)
        print(f"\n=== Zero Energy Debug (Iteration {iter}) ===")
        print(f"Displacement L2 norm: {u_norm:.6e}")
        
        # Get test function from displacement space
        V_u = u.function_space
        v = ufl.TestFunction(V_u)
        
        # Compute LHS: a(u, v) = integral of sigma(u):epsilon(v) * H(phi)
        epsilon_u = strain(u)
        epsilon_v = strain(v)
        mu, lmbda = self.mat.mu, self.mat.lmbda
        sigma_u = effective_stress_phi(mu, lmbda, u, phi)
        
        H_phi = heaviside_cp(phi, self._Delta)
        lhs_form = inner(sigma_u, epsilon_v) * H_phi * dx
        
        # We need to evaluate this for a specific v, so we use u itself
        lhs_value = assemble_scalar(form(inner(sigma_u, epsilon_u) * H_phi * dx))
        print(f"LHS integral (stiffness): {lhs_value:.6e}")
        
        # Check material volume
        volume_frac = volume_fraction(self.msh, phi)
        material_volume = assemble_scalar(form(H_phi * dx))
        total_volume = assemble_scalar(form(fem.Constant(self.msh, 1.0) * dx))
        print(f"Material volume fraction: {volume_frac:.6f}")
        print(f"Material volume: {material_volume:.6e} / {total_volume:.6e}")
        
        # Check if load vector exists (problem-specific, try to access if available)
        try:
            # This assumes the subclass might have a method to get RHS
            if hasattr(self, 'compute_load_vector'):
                rhs_value = self.compute_load_vector(u)
                print(f"RHS integral (load): {rhs_value:.6e}")
        except Exception as e:
            print(f"Could not compute RHS integral: {e}")
        
        # Save binary structure visualization
        print(f"Saving binary structure visualization...")
        topology, cell_types, geometry = plot.vtk_mesh(self.msh)
        grid = pv.UnstructuredGrid(topology, cell_types, geometry)
        
        # Create binary material indicator (1 where phi > 0, 0 elsewhere)
        phi_array = phi.x.array.real
        material_indicator = (phi_array > 0).astype(float)
        grid["material"] = material_indicator
        grid["phi"] = phi_array
        
        # Save VTK file
        vtk_file = os.path.join(self.result_dir, f"zero_energy_structure_iter_{iter}.vtk")
        grid.save(vtk_file)
        print(f"Saved structure to: {vtk_file}")
        
        # Create visualization plot
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(grid, scalars="material", cmap="binary", show_edges=True)
        plotter.add_text(f"Iteration {iter}: Material (white) vs Void (black)", 
                        position='upper_edge', font_size=10)
        plotter.view_xy()
        img_file = os.path.join(self.result_dir, f"zero_energy_binary_iter_{iter}.png")
        plotter.screenshot(img_file)
        plotter.close()
        print(f"Saved binary image to: {img_file}")
        
        # Also save contour plot
        plotter2 = pv.Plotter(off_screen=True)
        contour = grid.contour([0.0], scalars="phi")
        if contour.n_points > 0:
            plotter2.add_mesh(contour, color="red", line_width=3, label="φ=0 boundary")
            plotter2.add_mesh(grid.outline(), color="black")
            plotter2.view_xy()
            plotter2.set_background("white")
            contour_file = os.path.join(self.result_dir, f"zero_energy_contour_iter_{iter}.png")
            plotter2.screenshot(contour_file)
            print(f"Saved contour plot to: {contour_file}")
        else:
            print("Warning: No contour found (φ=0 surface may not exist)")
        plotter2.close()
        
        print("\nPossible causes:")
        if u_norm < 1e-10:
            print("  - Displacement is essentially zero (no deformation)")
        if volume_frac < 0.01:
            print("  - Very low material volume - structure may have disappeared")
        if material_volume < 1e-10:
            print("  - Material completely removed from domain")
        print("  - Material disconnected from load/boundary conditions")
        print("  - Numerical instability in solver")
        print("  - Check if boundary conditions are properly applied")
        print("="*50)
        
        warnings.warn(
            f"Strain energy is zero at iteration {iter}. "
            "This may indicate that the structure has become disconnected or invalid. "
            "Diagnostic files saved. Please check the level set function and boundary conditions."
        )
        exit(1)
        
def update_level_set(
    phi0: fem.Function,
    V_n: fem.Function,
    w: float=0.0,
    g: fem.Function = None,
    fixed_dofs: List[int]=None,
    dt: float=1e-5
) -> fem.Function:
    r"""
    Spread the velocity field defined on the level set to the entire domain.
    This function solves the Hamilton-Jacobi equation for level set update.
    
    .. math::
        \frac{ \partial \Phi }{ \partial t } = V_{n}(x) \left| \nabla \Phi \right| - w g(x)
        
    boundary conditions:
        V_n(x) = 0 on fixed dofs. 
    
    :param phi0: Initial level set function.
    :param V_n: Velocity field on the level set.
    :param dofs_fixed: Fixed degrees of freedom. 
    :param dt: Time step.
    :return: Updated level set function.
    """
    V = phi0.function_space
    phi_new = fem.Function(V)
    grad_phi_nom = ufl.sqrt(ufl.inner(ufl.grad(phi0), ufl.grad(phi0)) + 1e-8) 
    
    # enforce the V_n = 0 on fixed boundary
    if fixed_dofs is not None:
        V_n.x.array[fixed_dofs] = 0.0
    
    if g is None:
        g = fem.Function(V)
        g.x.array[:] = 0.0
    
    expr_update = phi0 + dt * (V_n * grad_phi_nom + w * g)
    phi_new.interpolate(fem.Expression(expr_update, V.element.interpolation_points()))
    return phi_new

def level_set_from_sdf(sdf:fem.Function, phi_value=0.0, inverse=True):
    """
    Create an isosurface level set function from a signed distance function.

    :param sdf: Signed distance function.
    :param iso_value: Isovalue for the level set.
    :return: Level set function. (ufl expression)
    """
    V = sdf.function_space
    if inverse:
        iso_expr = -sdf + phi_value 
    else:
        iso_expr = sdf - phi_value
    phi = fem.Function(V)
    phi.interpolate(fem.Expression(iso_expr, V.element.interpolation_points()))
    return phi
