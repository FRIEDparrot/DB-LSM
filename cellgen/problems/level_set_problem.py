from abc import abstractmethod, ABC
from pathlib import Path
from typing import Union

from dolfinx import mesh, fem, io, plot
import ufl
from dolfinx.fem import assemble_scalar
from dataclasses import dataclass, field
from tqdm import tqdm
import numpy as np
import os
import pyvista as pv
import time

from cellgen import stress_u
from cellgen.materials import MaterialProperty
from cellgen.mechanics import (
    strain, effective_strain_energy, effective_stress_u,
)
from cellgen.backend import (
    LSMBackend, LSMBackendConfig, ObjectiveResult
)
from cellgen.optim import OptimizationHistory
from cellgen.sdf import reinitialize_level_set, normalize_levelset
from cellgen.filters import (
    DistanceBasedFilter,
    HelmholtzFilter,
    AllenCahnFilter
)
from cellgen.plot import save_levelset_contour_2d
from cellgen.utils import (
    heaviside,
    dirac_delta_cp,
    volume_fraction_phi,
    min_mesh_size, element_volumes, node_mask_from_elem_mask,
)
from cellgen.utils.integrate_functions import heaviside_smooth


@dataclass
class LevelSetFinalResult:
    r"""Serialized final optimization state for pure level-set runs."""

    J: float
    phi: np.ndarray
    solid_frac: float
    target_vol_frac: float
    iter_num: int


@dataclass
class LevelSetProblemConfig:
    """
    Configuration parameters for level set topology optimization.
    """
    max_iterations: int = field(
        default=100,
        metadata={"doc": "Maximum number of optimization iterations."}
    )
    tol: float = field(
        default=1e-5,
        metadata={"doc": "Tolerance for convergence."}
    )
    # ------------ backend configs ---------------
    vol_frac: float = field(
        default=0.5,
        metadata={"doc": "Target volume fraction for the optimization."}
    )  # target volume fraction
    mu_lsm: float = field(
        default=0.1,
        metadata={"doc": "Regularization parameter mu for level set method for calculation of V_n."}
    )
    volume_penalty: float = field(
        default=10.0,
        metadata={"doc": "Volume punishment parameter for level set update."}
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
    # --------------- filter settings ------------------
    apply_sensitivity_filter: bool = field(
        # sensitivity filter from  https://doi.org/10.1007/s00158-014-1194-8
        # use weight function : e = \frac{ (d_{\max} - d)^{2}}{\sum_{i} (d_{\max} - d_{i})^{2}}
        default=True,
        metadata={"doc": "If True, use sensitivity filter for smoothing the shape sensitivity field."}
    )
    sensitivity_filter_radius: float = field(
        # this defines the factor, it multiply the h_min automatically in code for filter
        default=3.0,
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
    apply_allenChain_filter: bool = field(
        # apply the allen-Chain filter from https://www.sciencedirect.com/science/article/pii/S0021999125001147
        default=True,
        metadata={"doc": "If True, use Allen-Cahn filter for smoothing."}
    )
    allenChain_filter_epsilon_scale: float = field(
        default=0.6,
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
    result_filename: str = field(
        default="level_set_optimization_results.xdmf",
        metadata={"doc": "Filename for the XDMF optimization output."}
    )
    history_filename: str = field(
        default="convergence_history.csv",
        metadata={"doc": "Filename for the convergence history CSV."}
    )
    store_final_result: bool = field(
        default=False,
        metadata={"doc": "If True, save the final level set result to a NumPy file."}
    )
    final_result_filename: str = field(
        default="level_set_final_result.npy",
        metadata={"doc": "Filename for the saved final level set result."}
    )
    final_result_vf_tol: float = field(
        default=0.025,
        metadata={"doc": "Volume-fraction tolerance used when selecting the saved final result."}
    )
    save_all_iterations: bool = field(
        default=True,
        metadata={"doc": "If True, save results for all iterations. If False, only save the last iteration."}
    )
    save_result_plot: bool = field(
        default=False,
        metadata={"doc": "If True, save a 2D contour plot for the final iteration."}
    )
    result_plot: str = field(
        default="level_set_result.png",
        metadata={"doc": "Filename for the saved final iteration contour plot."}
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
    strict_boundary_mask: bool = field(
        default=False,
        metadata={"doc": "If True, use strict masking for boundary nodes in filters"}
    )
    reinit_interval: int = field(
        default=1,
        metadata={"doc": "Number of iterations between level set reinitialization (default: 1, i.e., reinitialize every iteration)."}
    )
    normalize_levelset: bool = field(
        default=False,
        metadata={"doc": "If True, normalize the level set function instead of reinitialization"}
    )
    norm_factor: float = field(
        default=3.0,
        metadata={"doc": "Normalization factor for level set function if normalize_levelset is True."}
    )

class LevelSetOptimProblem(ABC):
    r"""Define a Level-set Optimization problem

    Optimization problem definition

    .. math ::
       \text{Minimize}_{\partial D} \quad J (u) = \int_{\overline{D}} F(u) d\Omega

    Subject to:

    .. math ::
        \int_{D} E_{ijkl}  \varepsilon_{ij}(u) \varepsilon_{kl}(v) d \Omega = \int_{D} p v d\Omega + \int_{\partial D_{t}} \tau v dS  \\
        u|_{\partial D_{u}} = u_{0}  \qquad  \forall  v \in  U  \\
        \int_{D}d\Omega \leq V_{\max}

    Global Attributes
    -----------------
    config : LevelSetProblemConfig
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
    design_mask: np.ndarray
        nodal mask  to restrict design domain (1 for designable nodes, 0 for fixed void/material nodes).
    """

    def __init__(self,
                 mat: MaterialProperty,
                 msh: mesh.Mesh,
                 V1: fem.FunctionSpace,
                 phi0: fem.Function,
                 config: LevelSetProblemConfig,
                 design_mask: np.ndarray | None = None,
                 ):
        self.config = config
        self.mat = mat
        self.msh = msh
        self.V1 = V1     # V0 for scalar fields of phi

        self.elem_vols = element_volumes(msh)
        self.design_mask = design_mask if design_mask is not None else np.ones_like(self.elem_vols, dtype=bool)
        self.nodal_mask = node_mask_from_elem_mask(V1, self.design_mask, strict=config.strict_boundary_mask)

        self.h_min = min_mesh_size(msh)
        self.phi = self._reinitialize_level_set(phi0,  nodal_mask=self.nodal_mask)
        self.Delta = 1.5 * self.h_min  # smoothing parameter for dirac delta and heaviside functions
        self.result_dir = config.result_dir
        self.history = OptimizationHistory()

        lsm_cfg = LSMBackendConfig.from_problem_config(config)
        self._lsm_backend = LSMBackend(
            cfg=lsm_cfg,
            msh=self.msh,
            V_phi=self.V1,
            V_beta=self.V1,
            h_min=self.h_min,
            Delta=self.Delta,
            elem_mask=self.design_mask,
            nodal_mask=self.nodal_mask,
        )

        if config.apply_helmholtz_filter:
            self.helmholtz_filter = HelmholtzFilter(
                V=self.V1,
                h_min=self.h_min,
                alpha=config.helmholtz_filter_alpha
            )
        else:
            self.helmholtz_filter = None

        if config.apply_sensitivity_filter:
            self.sensitivity_filter = DistanceBasedFilter(
                msh=self.msh,
                rmin=config.sensitivity_filter_radius * self.h_min,
                p=config.sensitivity_filter_p,
                filter_type="node",
            )
        else:
            self.sensitivity_filter = None

        if config.apply_allenChain_filter:
            self.allen_chain_filter = AllenCahnFilter(
                V=self.V1,
                h_min=self.h_min,
                epsilon_scale=config.allenChain_filter_epsilon_scale,
                mobility=config.allenChain_filter_mobility,
                dt=config.allenChain_filter_dt,
                steps=config.allenChain_filter_steps,
            )
        else:
            self.allen_chain_filter = None

        # pre-compile the shape sensitivity expression
        V2 = fem.functionspace(self.msh, ("Lagrange", 1, (msh.geometry.dim, )))  # vector function space for displacement u
        self._u_interp = fem.Function(V2)
        self.phi_input = fem.Function(self.V1)
        phi_s = self.phi_input
        rho_s = heaviside(phi_s)
        epsilon_u = strain(self._u_interp)
        sigma_u = effective_stress_u(
            self.mat.mu, self.mat.lmbda, self._u_interp, rho_s, rho_min=1e-3
        )

        self._beta_expr = fem.Expression(
            -ufl.inner(sigma_u, epsilon_u),
            V1.element.interpolation_points
        )
        self._beta_fn = fem.Function(self.V1)
        self.timer = time.perf_counter()
        self.best_final_result: LevelSetFinalResult | None = None

    def _reinitialize_level_set(self, phi: fem.Function, nodal_mask: np.ndarray) -> fem.Function:
        """
        Reinitialize the level set function to maintain it as a signed distance function.

        :param phi: The input level set function to be reinitialized.
        :param nodal_mask: A boolean array indicating which nodes are designable (True) and which are fixed (False).
        :return: A new fem.Function representing the reinitialized level set function.
        """
        if self.config.normalize_levelset:
            phi_reinit = normalize_levelset(phi, h_min=self.h_min, nodal_mask=nodal_mask, factor=self.config.norm_factor)
        else:
            phi_reinit = reinitialize_level_set(phi, nodal_mask=nodal_mask)
        return phi_reinit

    @abstractmethod
    def compute_displacement(
        self,
        phi: fem.Function,
    ) -> fem.Function:
        r"""
        Compute the structural displacement field for given level set function.

        .. note ::
            use `effective_stress_u` in the real case, rather than projected mu and labda
            rho = heaviside_smooth(phi, self.Delta)

        :param phi: Current function phi (> 0 for material)
        :return: Structural displacement field u.
        """
        raise NotImplementedError(
            "Method to compute structural displacement should be implemented by subclasses."
        )

    def compute_shape_sensitivity(
        self,
        u: fem.Function,
        phi: fem.Function,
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
        self.phi_input.x.array[:] = phi.x.array[:]
        self.phi_input.x.scatter_forward()  # update ghost values for parallel consistency
        self._u_interp.x.array[:] = u.x.array[:]
        self._u_interp.x.scatter_forward()  # update ghost values for parallel consistency

        # only interpolate beta with compiled expression
        self._beta_fn.interpolate(self._beta_expr)
        self._beta_fn.x.scatter_forward()   # update ghost values after interpolation
        # normalize  beta to avoid too large/small values causing instability in level set update
        beta_max = np.max(np.abs(self._beta_fn.x.array)) 
        if beta_max > 1e-8:
            # make normalization
            self._beta_fn.x.array[:] /= beta_max  # normalize first
            self._beta_fn.x.scatter_forward()
        else:
            print(f"Warning: beta_max {beta_max} is very small, might cause instability in level set update.")
        return self._beta_fn

    def _initialize_solver(self):
        """
        automatically called before solving the equations.
        """
        # set up result directory
        result_dir = self.config.result_dir
        if result_dir is not None:
            if not os.path.exists(result_dir):
                os.makedirs(result_dir)

    def _build_final_result(self, phi: fem.Function) -> LevelSetFinalResult:
        r"""Assemble the final saved result from the terminal level-set state."""
        phi.x.scatter_forward()
        phi_values = phi.x.array.copy()
        objective_val = float(self._compute_strain_energy(phi=phi))
        solid_frac = float(volume_fraction_phi(self.msh, phi, elem_mask=self.design_mask))
        return LevelSetFinalResult(
            J=objective_val,
            phi=phi_values,
            solid_frac=solid_frac,
            target_vol_frac=float(self.config.vol_frac),
            iter_num=len(self.history.iterations),
        )

    def _maybe_update_best_final_result(
        self,
        phi: fem.Function,
        objective_val: float,
        solid_frac: float,
        iter_num: int,
    ) -> None:
        r"""Track the lowest-compliance level-set state within the final-result volume tolerance."""
        if abs(solid_frac - self.config.vol_frac) > self.config.final_result_vf_tol:
            return

        phi.x.scatter_forward()
        candidate = LevelSetFinalResult(
            J=float(objective_val),
            phi=phi.x.array.copy(),
            solid_frac=float(solid_frac),
            target_vol_frac=float(self.config.vol_frac),
            iter_num=iter_num,
        )
        if self.best_final_result is None or candidate.J < self.best_final_result.J:
            self.best_final_result = candidate

    def _select_final_result(self, phi: fem.Function) -> LevelSetFinalResult:
        r"""Select the saved final result using the best in-tolerance sample, with terminal-state fallback."""
        terminal_result = self._build_final_result(phi)
        self._maybe_update_best_final_result(
            phi=phi,
            objective_val=terminal_result.J,
            solid_frac=terminal_result.solid_frac,
            iter_num=terminal_result.iter_num,
        )
        return self.best_final_result if self.best_final_result is not None else terminal_result

    def _save_final_result(self, final_result: LevelSetFinalResult) -> None:
        r"""Save the final optimization state."""
        cfg = self.config
        if not cfg.store_final_result:
            return

        output_path = Path(cfg.result_dir) / cfg.final_result_filename
        comm = self.msh.comm
        if comm.size > 1:
            phi_all = comm.gather(final_result.phi, root=0)
            if comm.rank != 0:
                return
            final_result = LevelSetFinalResult(
                J=final_result.J,
                phi=np.concatenate(phi_all),
                solid_frac=final_result.solid_frac,
                target_vol_frac=final_result.target_vol_frac,
                iter_num=final_result.iter_num,
            )
        np.save(output_path, final_result, allow_pickle=True)

    def _save_final_result_plot(self, final_result: LevelSetFinalResult) -> None:
        r"""Save the final level-set contour from the terminal iteration."""
        cfg = self.config
        if not cfg.save_result_plot or self.msh.comm.size != 1 or self.msh.topology.dim != 2:
            return

        plot_path = Path(cfg.result_dir) / cfg.result_plot
        title = f"J={final_result.J:.4e}\nsolid={final_result.solid_frac:.3f}"
        save_levelset_contour_2d(
            msh=self.msh,
            phi=final_result.phi,
            title=title,
            output_path=plot_path,
        )

    def _compute_strain_energy(self, phi: fem.Function) -> float:
        r"""Compute the compliance-like strain energy for a level-set state."""
        u = self.compute_displacement(phi)
        rho = heaviside(phi)
        return assemble_scalar(
            fem.form(effective_strain_energy(
                self.mat.mu, self.mat.lmbda, rho, u, u,
            ))
        )

    def solve(self) -> fem.Function:
        r"""
        Solve the level set topology optimization problem.
        """
        cfg = self.config
        self._initialize_solver()
        progress_bar = tqdm(total=cfg.max_iterations, desc="LS iteration")

        # construct phi from self.phi (self.phi is only used for initialization)
        phi = self.phi
        xdmf = io.XDMFFile(
            self.msh.comm,
            os.path.join(self.result_dir, cfg.result_filename),
            "w"
        )
        xdmf.write_mesh(self.msh)
        self.history.clear()
        self.best_final_result = None

        for it in range(cfg.max_iterations):
            # 1. Compute structural displacement
            u = self.compute_displacement(phi)   # u was solved with old phi

            # 2. Compute sensitivity field
            beta = self.compute_shape_sensitivity(u, phi)
            if self.sensitivity_filter is not None:
                self.sensitivity_filter.apply_to_function(beta, design_mask=self.nodal_mask)

            # 3-4. Update level set function via backend (uses filtered beta and CFL dt)
            phi_new = self._lsm_backend.update(
                design_field=phi,
                objective=ObjectiveResult(
                    value=None,
                    gradient=beta),
            )
            assert self._lsm_backend.last_velocity is not None, "Velocity should be produced by LSM backend."
            V_n = self._lsm_backend.last_velocity
            # apply helmholtz filter smoothing
            if self.helmholtz_filter is not None:
                phi_new = self.helmholtz_filter.apply(phi_new)

            if self.allen_chain_filter is not None:
                phi_new = self.allen_chain_filter.apply(phi_new, nodal_mask=self.nodal_mask)

            phi_reinit = phi_new
            if it % self.config.reinit_interval == 0:
                phi_reinit = self._reinitialize_level_set(phi_new, nodal_mask=self.nodal_mask)

            # now if energy is computed with new phi, this is not consistent.
            self.post_processing(xdmf, progress_bar, phi, phi_reinit, u, it)
            assert len(phi.x.array) == len(phi_reinit.x.array), "Phi and reinitialized phi should have the same size."
            phi.x.array[:] = phi_reinit.x.array[:]

            # 6. Check convergence
            Gamma = self._check_convergence(phi, self.Delta, V_n)
            if Gamma < cfg.tol:
                print("Convergence achieved.")
                break
        if cfg.write_csv_log:
            self.history.save_csv(os.path.join(self.result_dir, cfg.history_filename))
        xdmf.close()
        final_result = self._select_final_result(phi)
        self._save_final_result(final_result)
        self._save_final_result_plot(final_result)

        return phi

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
        xdmf.write_function(phi_old, iter_num)

        vf_current = volume_fraction_phi(self.msh, phi_old, elem_mask=self.design_mask)
        rho = heaviside(phi_old)
        E_eps = assemble_scalar(
            fem.form(effective_strain_energy(
                self.mat.mu, self.mat.lmbda, rho, u_old, u_old,
            ))
        )
        # ---- store history ----
        now = time.perf_counter()
        delta_t = now - self.timer
        self.timer = now
        self.history.add_iteration(
            iter_num=iter_num + 1,
            vol_frac=vf_current,
            strain_energy=E_eps,
            delta_t=delta_t,
            phi_snapshot=phi_old.x.array.copy(),
        )
        self._maybe_update_best_final_result(
            phi=phi_old,
            objective_val=E_eps,
            solid_frac=vf_current,
            iter_num=iter_num + 1,
        )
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

        progress_bar.set_postfix({
            "Volume": f"{vf_current:.4f}",
            "Energy": f"{E_eps:.4e}",
            "DeltaT": f"{delta_t:.2f}s"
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

