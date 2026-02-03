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
import pyvista as pv 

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
from dolfinx.fem import assemble_scalar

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
        default=10.0,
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
        default=10.0,
        metadata={"doc": "Regularization parameter mu for level set method for calculation of V_n."}
    )
    velocity_factor: float = field(
        default=0.5,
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
    show_live_plot: bool = field(
        default=False,
        metadata={"doc": "If True, show live plots during optimization."}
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
                 config: LevelSetConfig=LevelSetConfig(),
        ):
        self.config = config
        self.mat = mat
        self.msh = msh
        self.V0 = V0   # V0 for scalar fields, V1 for vector fields (but we dont use V1 here)
        self.sdf = self.create_sdf()
        self.h_min = min_mesh_size(msh)
        self.phi = level_set_from_sdf(self.sdf, phi_value=0.0) 
        self.Delta = 1.5 * self.h_min  # smoothing parameter for dirac delta and heaviside functions 
        
        self._fixed_dofs = self.locate_fixed_dofs(self.V0, self.Delta) # fixed dofs for level set (on V0)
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
                rmin=config.sensitivity_filter_radius * self.h_min,
                p=config.sensitivity_filter_p,
            )
        else:
            self.sensitivity_filter = None
    
    @abstractmethod
    def locate_fixed_dofs(self, V0:fem.FunctionSpace, Delta) -> np.ndarray[bool]:
        """
        Locate fixed degrees of freedom for level set function.
        
        example:
        # you can also create shared boundary conditions here 
        self.fixed_boundary_bcs = .... 
        return fem.locate_dofs_geometrical(
            self.V0,
            lambda x: fem.locate_dofs_topological(....)    
        )
        """
        raise NotImplementedError(
            "Method to locate fixed dofs should be implemented by subclasses."
        )
        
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
        delta_phi = dirac_delta_cp(phi, self.Delta)
        
        lmbda_lsm_num = assemble_scalar(fem.form((1.0 / mu_lsm**2) * beta * delta_phi * nom_grad_phi * ufl.dx))
        lmbda_lsm_den = assemble_scalar(fem.form((1.0  / mu_lsm**2) * delta_phi * nom_grad_phi * ufl.dx))
        lmbda_lsm = - lmbda_lsm_num / (lmbda_lsm_den + 1e-8)  # calculate lmbda
        
        vol_frac = volume_fraction(self.msh, phi) 
        lmbda_lsm = lmbda_lsm + cfg.volume_penalty * (vol_frac - cfg.target_volume)
        
        if vol_frac < cfg.target_volume:
            lmbda_lsm = 0.0 # ufl.max_value(lmbda_lsm, 0.0)
        
        a = ufl.inner(mu_lsm ** 2 * V_n, psi) * ufl.dx
        L = - ufl.inner((beta + lmbda_lsm) * delta_phi, psi) * ufl.dx
        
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
        
    def _initialize_live_plot(self, phi:fem.Function):
        """
        Initialize live plot during optimization.
        """       
        cfg = self.config
        plotter = pv.Plotter()
        if cfg.show_live_plot:
            grid = pv.UnstructuredGrid(*plot.vtk_mesh(self.msh))
            
            # Level set is nodal
            grid.point_data["phi"] = phi.x.array.real
            
            # Main mesh
            plotter.add_mesh(
                grid,
                scalars="phi",
                cmap="coolwarm",
                show_edges=False
            )
            # Initial zero-level contour
            contour = grid.contour(isosurfaces=[0.0], scalars="phi")
            contour_actor = plotter.add_mesh(
                contour,
                color="black",
                line_width=3
            )
            plotter.view_xy()
            plotter.show(auto_close=False, interactive_update=True)
            self._plotter = plotter
            self._grid = grid
            self._contour_actor = contour_actor
        else:
            self._plotter = None
            self._grid = None
            self._contour_actor = None
    
    def _update_live_plot(self, phi:fem.Function):
        """
        Update live plot during optimization.
        """
        cfg = self.config
        if cfg.show_live_plot:
            plotter = self._plotter
            grid = self._grid
            # Update scalar field
            grid.point_data["phi"] = phi.x.array.real

            # Update zero level-set contour
            plotter.remove_actor(self._contour_actor)
            contour = grid.contour(isosurfaces=[0.0], scalars="phi")
            self._contour_actor = plotter.add_mesh(
                contour,
                color="black",
                line_width=3
            )
            plotter.update()
        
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
        
        if cfg.show_live_plot:
            self._initialize_live_plot(phi)
            
        for iter in range(cfg.max_iterations):
            # 1. Compute structural displacement
            u = self.compute_structural_displacement(phi)   # u was solved with old phi
            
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
                phi, V_n, w=0.0, g=None, dt=dt
            )
            # apply helmholtz filter smoothing
            if self.helmholtz_filter is not None:
                for _ in range(cfg.helmholtz_apply_times):
                    phi_new = self.helmholtz_filter.apply(phi_new, hmin=self.h_min)
            phi_reinit = reinitialize_level_set(phi_new)
            
            # now if energy is computed with new phi, this is not consistent.
            self.post_processing(xdmf, progress_bar, phi, phi_reinit, u, iter)
            
            phi.x.array[:] = phi_reinit.x.array[:]
            
            # live plot update
            if cfg.show_live_plot:
                self._update_live_plot(phi)
            
            # 6. Check convergence
            Gamma = self._check_convergence(phi, self.Delta, V_n)
            
            if Gamma < cfg.tol:
                print("Convergence achieved.")
                break
        xdmf.close()
        
    @use_material_params
    def post_processing(self, 
                        xdmf, 
                        progress_bar,
                        phi_old:fem.Function,
                        phi:fem.Function,
                        u_old:fem.Function, 
                        iter:int):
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
        def post_processing(self,xdmf,progress_bar,phi, u, iter, gamma):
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
        u_old.name = "displacement_old"
        xdmf.write_function(phi, iter)
        xdmf.write_function(u_old, iter)

        volume_frac = volume_fraction(self.msh, phi)
        E_eps = assemble_scalar(
            fem.form(effective_strain_energy(
                self.mat.mu, self.mat.lmbda, phi_old, u_old, u_old, self.Delta, 
            ))
        )
        # ---- store history ----
        self.history["iter"].append(iter)
        self.history["volume"].append(volume_frac)
        self.history["energy"].append(E_eps)

        # ---- write CSV log ----
        self.logger.writerow([iter, volume_frac, E_eps])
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
            "Energy": f"{E_eps:.4e}",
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
    
def update_level_set(
    phi0: fem.Function,
    V_n: fem.Function,
    w: float=0.0,
    g: fem.Function = None,
    dt: float=1e-5
) -> fem.Function:
    r"""
    Spread the velocity field defined on the level set to the entire domain.
    This function solves the Hamilton-Jacobi equation for level set update.
    
    .. math::
        \frac{ \partial \Phi }{ \partial t } = V_{n}(x) \left| \nabla \Phi \right| - w g(x)
        
    boundary conditions:
        NO BOUNDARY CONDITIONS APPLIED here, SINCE V_n = 0 should be enforced by 
            compute_velocity_function method on fixed dofs.
    
    :param phi0: Initial level set function.
    :param V_n: Velocity field on the level set.
    :param dofs_fixed: Fixed degrees of freedom. 
    :param dt: Time step.
    :return: Updated level set function.
    """
    V = phi0.function_space
    phi_new = fem.Function(V)
    grad_phi_nom = ufl.sqrt(ufl.inner(ufl.grad(phi0), ufl.grad(phi0)) + 1e-8)
    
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
