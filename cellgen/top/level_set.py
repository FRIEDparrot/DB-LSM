from abc import abstractmethod, ABC
from typing import Union

from dolfinx import mesh, fem, io, plot
import ufl
from dolfinx.fem import (
    assemble_scalar,
)
from dataclasses import dataclass, field
from tqdm import tqdm
import numpy as np
import os
import csv
import matplotlib.pyplot as plt
import pyvista as pv
from dolfinx.fem.petsc import LinearProblem
from typing import Any

from cellgen.materials import MaterialProperty
from cellgen.mechanics import (
    strain, effective_strain_energy, effective_stress_u
)
from cellgen.sdf import reinitialize_level_set
from cellgen.filters import (
    ElementSensitivityFilter,
    HelmholtzFilter,
    AllenCahnFilter
)
from cellgen.utils import (
    solve_linear_problem,
    dirac_delta_cp,
    volume_fraction,
    min_mesh_size,
    Hilbertian_norm
)
from cellgen.utils.integrate_functions import heaviside_smooth


"""
Level set Topology Optimization Solver Module
"""
@dataclass
class LevelSetConfig:
    """Configuration parameters for level set topology optimization.
    """
    target_volume: float = field(
        default=0.5, 
        metadata={"doc": "Target volume fraction for the optimization."}
    )  # target volume fraction
    max_iterations: int = field(
        default=100,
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
    # --------------- filter settings ------------------
    apply_sensitivity_filter: bool = field(
        # sensitivity filter from  https://doi.org/10.1007/s00158-014-1194-8
        # use weight function : e = \frac{ (d_{\max} - d)^{2}}{\sum_{i} (d_{\max} - d_{i})^{2}}
        default=True,
        metadata={"doc": "If True, use sensitivity filter for smoothing the shape sensitivity field."}
    )
    sensitivity_filter_radius: float = field(
        # this defines the factor, it multiple the h_min automatically in code for filter
        default=2.5,
        metadata={"doc": "Filter radius factor for sensitivity filter (only used if use_sensitivity_filter=True)."}
    )
    sensitivity_filter_p: float = field(
        default=1.0,
        metadata={"doc": "Exponent p for sensitivity filter weight function."}
    )
    apply_helmholtz_filter: bool = field(
        # helmholtz filter implemented from https://doi.org/10.1007/s00158-024-03870-3 
        # this might have bad effect on the result quality, use with caution.
        default=False,
        metadata={"doc": "If True, use Helmholtz filter for level set function smoothing."}
    )
    helmholtz_filter_alpha: float = field(
        default=0.1,
        metadata={"doc": "Helmholtz filter parameter alpha (only used if use_helmholtz_filter=True)."}
    )
    helmholtz_apply_times: int = field(
        default=1,
        metadata={"doc": "Number of times to apply Helmholtz filter per iteration."}
    )
    apply_allenChain_filter: bool = field(
        # apply the allen-Chain filter from https://www.sciencedirect.com/science/article/pii/S0021999125001147
        default=True,
        metadata={"doc": "If True, use Allen-Cahn filter for smoothing."}
    )
    allenChain_filter_epsilon_scale: float = field(
        default=0.75,
        metadata={"doc": "Epsilon scale factor for Allen-Cahn filter (only used if apply_allenChain_filter=True)."}
    )
    allenChain_filter_mobility: float = field(
        default=1.0,
        metadata={"doc": "Mobility parameter for Allen-Cahn filter (only used if apply_allenChain_filter=True)."}
    )
    allenChain_filter_dt: float = field(
        default=0.1,
        metadata={"doc": "Time step size for Allen-Cahn filter (only used if apply_allenChain_filter=True)."}
    )
    allenChain_filter_steps: int = field(
        default=1,
        metadata={"doc": "Number of steps to apply Allen-Cahn filter per iteration (only used if apply_allenChain_filter=True)."}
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
        default=0.1,
        metadata={"doc": "Regularization parameter mu for level set method for calculation of V_n."}
    )
    use_hilbertian_extension: bool = field(
        default=True,
        metadata={"doc": "If True, use Hilbertian extension method to compute velocity field V_n. "
                         "If False, use standard mass-matrix formulation."}
    )
    velocity_factor: float = field(
        default=1.0,
        metadata={"doc": "Factor to scale the dt on V_n."}
    )
    save_levelset_image: bool = field(
        default=False,
        metadata={"doc": "If True, save level set function images during optimization."}
    )
    save_frequency: int = field(
        default=10,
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
    write_csv_log: bool = field(
        default=True,
        metadata={"doc": "If True, write convergence log to CSV file."}
    )
    show_live_plot: bool = field(
        default=False,
        metadata={"doc": "If True, show live plot of level set function during optimization."},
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
    V0 : fem.FunctionSpace
        Scalar function space (P1 Lagrange) for level set function φ,
        velocity field V_n, and other scalar fields.
    phi0: fem.Function
        Initial level set function (signed distance function).
    """
    
    def __init__(self,
            mat: MaterialProperty,
            msh: mesh.Mesh,
            V0: fem.FunctionSpace,
            phi0: fem.Function,
            config: LevelSetConfig=LevelSetConfig(),
        ):
        self.config = config
        self.mat = mat
        self.msh = msh
        self.V0 = V0                   # V0 for scalar fields of phi
        self.h_min = min_mesh_size(msh)
        self.phi = reinitialize_level_set(phi0)
        self.Delta = 1.5 * self.h_min  # smoothing parameter for dirac delta and heaviside functions
        self._fixed_dofs = self.locate_fixed_dofs(self.V0, self.Delta) # fixed dofs for level set (on V0)
        self.bcs = [fem.dirichletbc(0.0, self._fixed_dofs, self.V0)] if self._fixed_dofs is not None else []
        self.result_dir = config.result_dir
        self.history = None
        
        if config.apply_helmholtz_filter:
            self.helmholtz_filter = HelmholtzFilter(
                V=self.V0,
                bcs=self.bcs,
                h_min=self.h_min,
                alpha=config.helmholtz_filter_alpha
            )
        else:
            self.helmholtz_filter = None

        if config.apply_sensitivity_filter:
            self.sensitivity_filter = ElementSensitivityFilter(
                msh=self.msh,
                rmin=config.sensitivity_filter_radius * self.h_min,
                p=config.sensitivity_filter_p,
                filter_type="node",
            )
        else:
            self.sensitivity_filter = None

        if config.apply_allenChain_filter:
            self.allen_chain_filter = AllenCahnFilter(
                V=self.V0,
                h_min=self.h_min,
                epsilon_scale=config.allenChain_filter_epsilon_scale,
                mobility=config.allenChain_filter_mobility,
                dt=config.allenChain_filter_dt,
                steps=config.allenChain_filter_steps
            )
        else:
            self.allen_chain_filter = None

    @abstractmethod
    def locate_fixed_dofs(self, V0:fem.FunctionSpace, Delta) -> Union[np.ndarray | None]:
        """
        Locate fixed degrees of freedom for level set function.
        
        example:
        return fem.locate_dofs_geometrical(
            self.V0,
            lambda x: fem.locate_dofs_topological(....)    
        )
        return :
            - np.ndarray[bool] of dof indices to be fixed (Dirichlet BCs applied)
            - or None if no fixed dofs are needed
        """
        raise NotImplementedError(
            "Method to locate fixed dofs should be implemented by subclasses."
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
    
    def compute_shape_sensitivity( 
        self,
        u: fem.Function,
        phi: fem.Function
    ) -> fem.Function:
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
        rho = heaviside_smooth(phi, self.Delta)
        sigma_u = effective_stress_u(mu, lmbda, rho, u)
        beta = -ufl.inner(sigma_u, epsilon_u)

        # compute the function value of beta
        beta_func = fem.Function(self.V0)
        beta_func.interpolate(
            fem.Expression(beta, self.V0.element.interpolation_points)
        )
        
        # normalize  beta to avoid too large/small values causing instability in level set update
        beta_max = np.max(np.abs(beta_func.x.array)) 
        if beta_max > 1e-8:
            beta_func.x.array[:] = beta_func.x.array / beta_max
            beta_func.x.scatter_forward()  # update ghost values after normalization
        else:
            print(f"Warning: beta_max {beta_max} is very small, might cause instability in level set update.")
        return beta_func
    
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

        grad_phi = ufl.grad(phi)
        nom_grad_phi = ufl.sqrt(ufl.inner(grad_phi, grad_phi) + 1e-8) 
        delta_phi = dirac_delta_cp(phi, self.Delta)
        
        lmbda_lsm_num = assemble_scalar(fem.form((1.0 / mu_lsm**2) * beta * delta_phi * nom_grad_phi * ufl.dx))
        lmbda_lsm_den = assemble_scalar(fem.form((1.0  / mu_lsm**2) * delta_phi * nom_grad_phi * ufl.dx))
        lmbda_lsm = - lmbda_lsm_num / (lmbda_lsm_den + 1e-8**2)  # calculate lmbda
        vol_frac = volume_fraction(self.msh, phi)

        # correct the volume penalty into a correct scale. 
        vol_error = vol_frac - cfg.target_volume
        volume_correction = (cfg.volume_penalty * (abs(lmbda_lsm) + 1e-8) * vol_error)
        lmbda_lsm = lmbda_lsm + volume_correction
        if vol_frac < cfg.target_volume:
            lmbda_lsm = 0.0 # ufl.max_value(lmbda_lsm, 0.0)

        if cfg.use_hilbertian_extension:
            V_sol = solve_hilbertian_velocity(
                V0=self.V0, a_diff=1.0*self.h_min**2,
                beta=beta, lmbda=lmbda_lsm, delta_phi=delta_phi,
                bcs=self.bcs,
            )
            return V_sol
        else:
            V_n = ufl.TrialFunction(self.V0)
            psi = ufl.TestFunction(self.V0)
            a = ufl.inner(mu_lsm ** 2 * V_n, psi) * ufl.dx
            L = - ufl.inner((beta + lmbda_lsm) * delta_phi, psi) * ufl.dx
            V_sol = fem.Function(self.V0)
            solve_linear_problem(a, L, V_sol, bcs=self.bcs)
            return V_sol

    def _initialize_solver(self):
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
        if cfg.show_live_plot:
            plotter = pv.Plotter()
            grid = pv.UnstructuredGrid(*plot.vtk_mesh(self.msh))
            
            # Level set is nodal
            grid.point_data["phi"] = phi.x.array.real
            
            # Main mesh with phi field
            grid_actor = plotter.add_mesh(
                grid,
                scalars="phi",
                cmap="coolwarm",
                show_edges=False,
                opacity=0.8
            )
            # Initial zero-level contour
            contour = grid.contour(isosurfaces=[0.0], scalars="phi")
            if contour.n_points > 0:
                contour_actor = plotter.add_mesh(
                    contour,
                    color="black",
                    line_width=3
                )
            else:
                contour_actor = None
            
            plotter.view_xy()
            plotter.show(auto_close=False, interactive_update=True)
            self._plotter = plotter
            self._grid = grid
            self._grid_actor = grid_actor
            self._contour_actor = contour_actor
        else:
            self._plotter = None
            self._grid = None
            self._grid_actor = None
            self._contour_actor = None
    
    def _update_live_plot(self, phi:fem.Function):
        """
        Update live plot during optimization.
        """
        cfg = self.config
        if cfg.show_live_plot:
            plotter = self._plotter
            grid = self._grid
            
            # Update scalar field on the grid
            grid.point_data["phi"] = phi.x.array.real
            
            # Remove old actors and add updated ones
            plotter.remove_actor(self._grid_actor)
            self._grid_actor = plotter.add_mesh(
                grid,
                scalars="phi",
                cmap="coolwarm",
                show_edges=False,
                opacity=0.8
            )
            
            # Update zero level-set contour
            if self._contour_actor is not None:
                plotter.remove_actor(self._contour_actor)
            
            contour = grid.contour(isosurfaces=[0.0], scalars="phi")
            if contour.n_points > 0:  # Check if contour is not empty
                self._contour_actor = plotter.add_mesh(
                    contour,
                    color="black",
                    line_width=3
                )
            else:
                # If contour is empty, set actor to None
                self._contour_actor = None
            
            plotter.update()
        
    def solve(self):
        r"""
        Solve the level set topology optimization problem.
        
        This method should be implemented by subclasses to define the optimization loop.
        """
        cfg = self.config
        self._initialize_solver()
        progress_bar = tqdm(total=cfg.max_iterations, desc="LS iteration")
        
        # construct phi from self.phi (self.phi is only used for initialization)
        phi = self.phi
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
        if cfg.write_csv_log:
            self.log_file = open(os.path.join(self.result_dir, "convergence.csv"), "w", newline="")
            self.logger = csv.writer(self.log_file)
            self.logger.writerow(["iter", "volume_fraction", "strain_energy", "gamma"])
        
        self._initialize_live_plot(phi)

        for it in range(cfg.max_iterations):
            # 1. Compute structural displacement
            u = self.compute_structural_displacement(phi)   # u was solved with old phi
            
            # 2. Compute sensitivity field
            beta = self.compute_shape_sensitivity(u, phi)
            if self.sensitivity_filter is not None:
                beta = self.sensitivity_filter.apply_to_function(beta)

            # 3. Compute normal velocity field 
            V_n = self.compute_velocity_function(phi, beta)
            V_max = np.max(np.abs(V_n.x.array))
            dt = self.h_min /(1.0 * V_max + 1e-8) * cfg.velocity_factor  # CFL condition 
            
            # 4. Update level set function
            phi_new = update_level_set(
                phi, V_n, w=0.0, g=None, dt=dt
            )
            # apply helmholtz filter smoothing
            if self.helmholtz_filter is not None:
                for _ in range(cfg.helmholtz_apply_times):
                    phi_new = self.helmholtz_filter.apply(phi_new)

            if self.allen_chain_filter is not None:
                phi_new = self.allen_chain_filter.apply(phi_new)

            phi_reinit = reinitialize_level_set(phi_new)
            
            # now if energy is computed with new phi, this is not consistent.
            self.post_processing(xdmf, progress_bar, phi, phi_reinit, u, it)
            phi.x.array[:] = phi_reinit.x.array[:]

            # 6. Check convergence
            Gamma = self._check_convergence(phi, self.Delta, V_n)
            if Gamma < cfg.tol:
                print("Convergence achieved.")
                break
            self._update_live_plot(phi)
        xdmf.close()
    
    def post_processing(self,
                        xdmf,
                        progress_bar,
                        phi_old:fem.Function,
                        phi:fem.Function,
                        u_old:fem.Function,
                        iter_num:int):
        r"""
        Post-processing after each optimization iteration.
        
        Users can override this method to add custom plotting, analysis, or additional fields.
        All results are saved to a single XDMF file with time steps.
        
        :param xdmf: Open XDMF file handle for writing.
        :param progress_bar: tqdm progress bar object for updating iteration status.
        :param phi_old:
        :param phi: Current level set function.
        :param u_old: structural displacement field.
        :param iter_num: Current iteration number.
        """
        # Example: Save level set function and displacement to XDMF files
        cfg = self.config
        phi.name = "level_set"
        xdmf.write_function(phi, iter_num)
        
        volume_frac = volume_fraction(self.msh, phi)
        rho = heaviside_smooth(phi_old, self.Delta)
        E_eps = assemble_scalar(
            fem.form(effective_strain_energy(
                self.mat.mu, self.mat.lmbda, rho, u_old, u_old,
            ))
        )
        # ---- store history ----
        self.history["iter"].append(iter_num)
        self.history["volume"].append(volume_frac)
        self.history["energy"].append(E_eps)

        # ---- write CSV log ----
        if cfg.write_csv_log:
            self.logger.writerow([iter_num, volume_frac, E_eps])
            self.log_file.flush()

        # ---- save PNG snapshot every N steps ----
        if iter_num % self.config.save_frequency == 0  and cfg.save_levelset_image:
            topology, cell_types, geometry = plot.vtk_mesh(self.msh)
            grid = pv.UnstructuredGrid(topology, cell_types, geometry) 
            grid["phi"] = phi.x.array.real
            
            plotter = pv.Plotter(off_screen=True)
            contour = grid.contour([0.0])
            if contour.n_points > 0:  # Check if contour is not empty
                plotter.add_mesh(contour, color="white")
            else:
                # Fallback: show the phi field instead
                plotter.add_mesh(grid, scalars="phi", cmap="coolwarm", show_edges=True)
            plotter.view_xy()
            plotter.set_background("black")
            plotter.screenshot(os.path.join(self.result_dir, f"iter_{iter_num:04d}.png"))
            plotter.close()

        # ---- update live plot of convergence ----
        if iter_num > 0 and iter_num % self.config.save_frequency == 0:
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
    :param w: Weight for the additional term g (if any).
    :param g: Additional term for level set update (e.g., regularization, user-defined field).
    :param dt: Time step.
    :return: Updated level set function.
    """
    V = phi0.function_space
    phi_new = fem.Function(V)
    nom_grad_phi = ufl.sqrt(ufl.inner(ufl.grad(phi0), ufl.grad(phi0)) + 1e-10**2)
    
    if g is None:
        g = fem.Function(V)
        g.x.array[:] = 0.0
    
    expr_update = phi0 + dt * (V_n * nom_grad_phi + w * g)
    phi_new.interpolate(fem.Expression(expr_update, V.element.interpolation_points))
    return phi_new

def solve_hilbertian_velocity(
    V0: fem.FunctionSpace,
    a_diff: float | fem.Constant,
    beta: fem.Function,
    lmbda: float,
    delta_phi: Any,
    bcs: list[fem.DirichletBC] | None = None,
    normalize: bool = True,
) -> fem.Function:
    r"""
    Solve for the Hilbertian-regularized velocity extension :math:`V^*`.

    **Mathematical background**

    Instead of the standard mass-matrix formulation

    .. math::
        \int_D \mu^2 V_n \psi \, dx
        = -\int_D (\beta + \lambda)\,\delta(\Phi)\,\psi \, dx,

    the Hilbertian method replaces the LHS with the :math:`H^1(D)` inner product,
    yielding the reaction-diffusion weak problem: find
    :math:`\bar V \in H^1(D)` s.t.

    .. math::
        \underbrace{\int_D a\,\nabla\bar V \cdot \nabla X
        + \bar V\, X \, dx}_{\text{LHS: }(\bar V, X)_{H^1}}
        = \underbrace{-\int_D (\beta + \lambda)\,\delta(\Phi)\, X \, dx}_{\text{RHS}}
        \quad \forall X \in H^1(D).

    This is the weak form of the PDE

    .. math::
        -a\,\Delta \bar V + \bar V
        = -(\beta + \lambda)\,\delta(\Phi) \quad \text{in } D,

    where the diffusion coefficient :math:`a = (c \cdot h_{\min})^2` sets the
    characteristic smoothing length :math:`l = \sqrt{a}`.

    After solving, the velocity is normalized (eq. 2.1.6):

    .. math::
        V^* = -\frac{\bar V}{\|\bar V\|_{H^1}}.

    **Why this is better than the standard formulation**

    * Gains 2 derivatives in regularity (:math:`H^{s+2}` vs :math:`H^s`).
    * Mesh-independent convergence — no need to increase transport iterations
      with mesh refinement.
    * Smooth extension into the void region; no "void problem" where the velocity
      collapses to :math:`-\eta`.

    :param V0:        Scalar ``fem.FunctionSpace`` on the design domain :math:`D`.
    :param a_diff:    Diffusion coefficient :math:`a = (c \cdot h_{\min})^2`.
                      Pass either a plain ``float`` or a ``fem.Constant``.
    :param beta:      Shape derivative density :math:`\beta` (``fem.Function`` on ``V0``).
    :param lmbda:     Lagrange multiplier (volume constraint), scalar ``float``.
    :param delta_phi: UFL expression for the smeared Dirac delta
                      :math:`\delta(\Phi)` (e.g. from ``dirac_delta_cp``).
    :param bcs:       Optional list of Dirichlet BCs applied to the velocity.
                      Pass ``None`` (default) for a pure Neumann problem.
    :param normalize: If ``True`` (default), return :math:`V^* = -\bar V / \|\bar V\|_{H^1}`.
                      If ``False``, return the raw solution :math:`\bar V` (useful for
                      debugging or when the caller handles normalization).
    :return:          ``fem.Function`` on ``V0`` containing :math:`V^*`
                      (or :math:`\bar V` when ``normalize=False``).
    """
    if bcs is None:
        bcs = []

    # Ensure a_diff is a UFL-compatible scalar
    if isinstance(a_diff, (int, float)):
        a_diff = fem.Constant(V0.mesh, float(a_diff))

    V_bar = ufl.TrialFunction(V0)
    X = ufl.TestFunction(V0)

    # LHS: (V_bar, X)_{H^1} = int_D (a grad V_bar . grad X + V_bar X) dx
    a_form = (
        a_diff * ufl.inner(ufl.grad(V_bar), ufl.grad(X))
        + ufl.inner(V_bar, X)
    ) * ufl.dx

    # RHS: -int_D (beta + lmbda) * delta(phi) * X dx
    #   Note: |grad phi| is intentionally omitted here.  The smeared delta
    #   delta_phi already carries units of 1/length; the Hilbertian method
    #   does not require the |grad phi| surface-measure factor because the
    #   H^1 extension distributes the boundary information globally through
    #   the diffusion term.
    lmbda_const = fem.Constant(V0.mesh, float(lmbda))
    L_form = ufl.inner(-(beta + lmbda_const) * delta_phi, X) * ufl.dx

    # Solve the linear system
    problem = LinearProblem(
        a_form,
        L_form,
        bcs=bcs,
        petsc_options_prefix="lsm_sens",
        petsc_options={"ksp_type": "cg", "pc_type": "hypre"},
    )
    V_bar_sol: fem.Function = problem.solve()

    if not normalize:
        return V_bar_sol

    # Normalise: V* = -V_bar / ||V_bar||_{H^1}
    norm_val = Hilbertian_norm(a_diff, V_bar_sol)
    if norm_val < 1e-14:
        # Degenerate case — velocity is essentially zero; return as-is
        return V_bar_sol

    V_star = fem.Function(V0)
    V_star.x.array[:] = V_bar_sol.x.array / norm_val
    return V_star