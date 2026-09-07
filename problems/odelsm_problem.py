from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
import time
from pathlib import Path

from dolfinx import fem, io, mesh, plot
from dolfinx.fem import assemble_scalar
import numpy as np
import pyvista as pv
from tqdm import tqdm
import ufl

from cellgen.backend import ODELSMBackend, ODELSMBackendConfig, ObjectiveResult
from cellgen.interfaces import DensityDisplacementInterface
from cellgen.filters import DistanceBasedFilter
from cellgen.materials import MaterialProperty
from cellgen.mechanics import effective_lame_params, effective_strain_energy, strain, stress_e
from cellgen.optim import OptimizationHistory
from cellgen.postprocessing import consist_density
from cellgen.plot import save_threshold_contour_2d
from cellgen.utils import (
    CachedL2Projector,
    element_volumes,
    heaviside,
    min_mesh_size,
    node_mask_from_elem_mask,
    volume_fraction_phi,
)

r"""
ODE-driven level-set method for topology optimization.

.. seealso::

   Liu, Yang, Cheng Yang, Peng Wei, Pingzhang Zhou, and Jianbin Du.
   "An ODE-Driven Level-Set Density Method for Topology Optimization."
   Computer Methods in Applied Mechanics and Engineering 387 (2021): 114159.
"""


@dataclass
class ODELSMProblemConfig:
    vol_frac: float
    penalty: float = 3.0
    rho_min: float = 1e-3
    rho_max: float = 1.0
    initialize_density_at_first: float | None = 0.1
    phi_init: float = 0.1
    max_iterations: int = 100
    dt: float = 0.01
    volume_relaxation_prop: float = 0.4
    volume_relax_iterations: int | None = None
    regularization_factor: float = 0.1
    regularization_interval: int = 4
    lagrange_lower: float = -1.0e3
    lagrange_upper: float = 1.0e3
    volume_tolerance: float = 1.0e-3
    max_bisection_iter: int = 100
    lagrange_tolerance: float = 1.0e-12
    apply_sensitivity_filter: bool = True
    sensitivity_filter_radius: float = 3.0
    sensitivity_filter_p: float = 1.0
    result_dir: str = "ode_lsm_optim_results"
    result_filename: str = "ode_lsm_optimization_results.xdmf"
    history_filename: str = "convergence_history.csv"
    save_all_iterations: bool = True
    save_frequency: int = 1
    save_levelset_image: bool = False
    save_best_result_plot: bool = False
    best_result_plot: str = "ode_lsm_best_result.png"
    store_best_result: bool = False
    best_result_filename: str = "odelsm_best_result.npy"
    write_csv_log: bool = True
    strict_boundary_mask: bool = False
    progress_bar: bool = True
    objective_tolerance: float = 1.0e-4
    convergence_window: int = 5
    min_converged_iterations: int = 50
    compute_consist_compliance: bool = False

@dataclass
class ODELSMResult:
    phi: np.ndarray
    rho: np.ndarray
    solid_frac: float

class ODELSMProblem(
    ABC,
    DensityDisplacementInterface,
):
    r"""
    Base class for ODE-driven level-set topology optimization.
    """

    def __init__(
            self,
            mat: MaterialProperty,
            msh: mesh.Mesh,
            V0: fem.FunctionSpace,
            V1: fem.FunctionSpace,
            rho0: fem.Function,
            phi0: fem.Function,
            config: ODELSMProblemConfig,
            design_mask: np.ndarray | None = None,
    ):
        self.config = config
        self.mat = mat
        self.msh = msh
        self.V0 = V0
        self.V1 = V1
        self.elem_vols = element_volumes(msh)
        self.h_min = min_mesh_size(msh)

        self.design_mask = (
            design_mask.astype(bool, copy=True)
            if design_mask is not None
            else np.ones_like(self.elem_vols, dtype=bool)
        )
        self.nodal_mask = node_mask_from_elem_mask(
            V1,
            self.design_mask,
            strict=config.strict_boundary_mask,
        )
        self.rho0 = fem.Function(self.V0, name="rho0")
        self.rho0.x.array[:] = rho0.x.array
        if config.initialize_density_at_first is not None:
            self.rho0.x.array[self.design_mask] = config.initialize_density_at_first
        self.rho0.x.scatter_forward()

        self.phi = fem.Function(self.V1, name="phi")
        self.phi.x.array[:] = phi0.x.array
        self.phi.x.array[self.nodal_mask] = config.phi_init
        self.phi.x.scatter_forward()

        self.history = OptimizationHistory()
        self.timer = time.perf_counter()

        if config.apply_sensitivity_filter:
            self.sensitivity_filter = DistanceBasedFilter(
                msh=self.msh,
                rmin=config.sensitivity_filter_radius * self.h_min,
                p=config.sensitivity_filter_p,
                filter_type="element",
            )
        else:
            self.sensitivity_filter = None

        backend_cfg = ODELSMBackendConfig.from_problem_config(config)
        self._ode_backend = ODELSMBackend(
            cfg=backend_cfg,
            V1=self.V1,
            nodal_mask=self.nodal_mask,
        )
        self._l2_projector = CachedL2Projector(self.V1)

        self._consist_compliance_filter = DistanceBasedFilter(msh, rmin=1.5 * self.h_min, p=1.0) if config.compute_consist_compliance else None
        self._last_consist_compliance = None

    @abstractmethod
    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        r"""Compute the structural displacement for the current density-derived stiffness."""
        raise NotImplementedError

    def _update_consist_compliance(self, rho: np.ndarray) :
        if not self.config.compute_consist_compliance or self._consist_compliance_filter is None:
            return 
        rho_filtered = consist_density(
            rho, 
            vol_frac=self.config.vol_frac,
            density_filter=self._consist_compliance_filter,
            filter_type="pf", 
            design_mask=self.design_mask,
        )
        mu, lmbda = effective_lame_params(self.mat.E, self.mat.nu, rho_filtered)
        mu_fn, lmbda_fn = fem.Function(self.V0), fem.Function(self.V0)
        mu_fn.x.array[:] = mu
        lmbda_fn.x.array[:] = lmbda
        u: fem.Function = self.compute_displacement(mu_fn, lmbda_fn) 
        eps_u = strain(u)
        sgm_u = stress_e(mu=mu_fn, lmbda=lmbda_fn, epsilon=eps_u)
        J = fem.assemble_scalar(fem.form(
            ufl.inner(sgm_u, eps_u) * ufl.dx
        ))
        self._last_consist_compliance = J

    def _compute_density_response(
            self,
            phi: fem.Function,
    ) -> tuple[fem.Function, fem.Function, fem.Function]:
        cfg = self.config
        rho_fn = fem.Function(self.V0, name="rho")
        if phi is self.phi:
            rho_fn.x.array[:] = self.rho0.x.array
        else:
            rho_expr = heaviside(phi)
            rho_fn.interpolate(fem.Expression(rho_expr, self.V0.element.interpolation_points))
            rho_fn.x.array[:] = cfg.rho_min + (cfg.rho_max - cfg.rho_min) * rho_fn.x.array
            rho_fn.x.array[~self.design_mask] = self.rho0.x.array[~self.design_mask]
        rho_fn.x.scatter_forward()
        self._update_consist_compliance(rho=rho_fn.x.array)
        mu_arr, lmbda_arr = effective_lame_params(
            E=self.mat.E,
            nu=self.mat.nu,
            rho=rho_fn.x.array,
            penalty=cfg.penalty,
            rho_min=cfg.rho_min,
            rho_max=cfg.rho_max,
        )
        mu_fn = fem.Function(self.V0)
        lmbda_fn = fem.Function(self.V0)
        mu_fn.x.array[:] = mu_arr
        lmbda_fn.x.array[:] = lmbda_arr
        return rho_fn, mu_fn, lmbda_fn

    def _compute_nodal_update_signal(
            self,
            rho_fn: fem.Function,
            u: fem.Function,
    ) -> fem.Function:
        cfg = self.config
        eps_u = strain(u)
        sigma_u0 = stress_e(mu=self.mat.mu, lmbda=self.mat.lmbda, epsilon=eps_u)
        v = ufl.TestFunction(self.V0)
        J_expr = ufl.inner(sigma_u0, eps_u) * v * ufl.dx
        J_cell = fem.assemble_vector(fem.form(J_expr)).array
        J_avg = J_cell / self.elem_vols

        rho_arr = rho_fn.x.array
        # compute dJ_drho 
        dJ_drho = -cfg.penalty * (1.0 - cfg.rho_min) * rho_arr ** (cfg.penalty - 1.0) * J_avg
        if self.sensitivity_filter is not None:
            dJ_drho = self.sensitivity_filter.apply(dJ_drho, design_mask=self.design_mask)
        dJ_drho[~self.design_mask] = 0.0
        dJ_drho = -dJ_drho

        beta_dg0 = fem.Function(self.V0)
        beta_dg0.x.array[:] = dJ_drho
        beta_cg1 = self._l2_projector.project(beta_dg0)
        beta_cg1.x.array[~self.nodal_mask] = 0.0
        beta_cg1.x.scatter_forward()

        beta_max = np.max(np.abs(beta_cg1.x.array[self.nodal_mask]))
        if beta_max > 1e-8:
            beta_cg1.x.array[self.nodal_mask] /= beta_max
            beta_cg1.x.scatter_forward()
        else:
            print("The maximum sensitivity is too small:", beta_max)
        return beta_cg1

    def _penalized_density_field(self, rho_fn: fem.Function) -> fem.Function:
        r"""Return the SIMP-penalized density field used by the constitutive law."""
        cfg = self.config
        rho_penalized = fem.Function(self.V0)
        rho_penalized.x.array[:] = (
            cfg.rho_min
            + (cfg.rho_max - cfg.rho_min) * rho_fn.x.array ** cfg.penalty
        )
        rho_penalized.x.scatter_forward()
        return rho_penalized

    def _initialize_solver(self) -> None:
        if self.config.result_dir is not None and not os.path.exists(self.config.result_dir):
            os.makedirs(self.config.result_dir)

    def _target_volume_fraction(self, iteration: int) -> float:
        n_relax = self._volume_relax_iterations()
        if n_relax <= 0:
            return self.config.vol_frac
        relax_factor = max(0.0, 1.0 - iteration / n_relax)
        vf = self.config.vol_frac + (1.0 - self.config.vol_frac) * relax_factor
        return vf

    def _volume_relax_iterations(self) -> int:
        cfg = self.config
        if cfg.volume_relax_iterations is not None:
            return max(int(cfg.volume_relax_iterations), 0)
        return max(int(round(cfg.max_iterations * cfg.volume_relaxation_prop)), 0)

    def _apply_regularization(
            self,
            phi_new: fem.Function,
            iteration: int,
    ) -> fem.Function:
        cfg = self.config
        n_relax = self._volume_relax_iterations()
        if (
            iteration <= n_relax
            or cfg.regularization_interval <= 0
            or iteration % cfg.regularization_interval != 0
        ):
            return phi_new
        phi_reg = fem.Function(self.V1)
        phi_reg.x.array[:] = phi_new.x.array
        phi_reg.x.array[self.nodal_mask] *= cfg.regularization_factor
        phi_reg.x.scatter_forward()
        return phi_reg

    def _has_converged(self, objective_history: list[float], iteration: int) -> bool:
        cfg = self.config
        if iteration <= max(self._volume_relax_iterations(), cfg.min_converged_iterations):
            return False
        window = cfg.convergence_window
        if len(objective_history) < window + 1:
            return False
        current = objective_history[-1]
        if abs(current) <= 1e-12:
            return False
        recent = objective_history[-(window + 1):-1]
        rel = [abs(current - prev) / abs(current) for prev in recent]
        return all(val < cfg.objective_tolerance for val in rel)

    def _save_final_density_plot(self) -> None:
        cfg = self.config
        if not cfg.save_best_result_plot or self.msh.comm.size != 1 or self.msh.topology.dim != 2:
            return

        last_record = self.history.last()
        phi_values = last_record.get("phi_snapshot")
        if phi_values is None:
            return
        objective_val = self.history.strain_energies[-1] if self.history.strain_energies else float("nan")
        phi_values = np.asarray(phi_values, dtype=float)
        solid_frac = float(np.mean(phi_values[self.nodal_mask] > 0))
        plot_path = Path(cfg.result_dir) / cfg.best_result_plot
        title = f"J={objective_val:.4e}\nsolid={solid_frac:.3f}"
        save_threshold_contour_2d(
            msh=self.msh,
            values=phi_values,
            threshold=0,
            title=title,
            data_type="point",
            output_path=plot_path,
        )

    def solve(self) -> fem.Function:
        r"""Solve the ODE-LSM topology optimization problem."""
        cfg = self.config
        self._initialize_solver()
        self.history.clear()
        objective_history: list[float] = []
        progress_bar = tqdm(
            total=cfg.max_iterations,
            desc="ODE-LSM iteration",
            disable=not cfg.progress_bar,
        )
        phi = self.phi.copy()

        xdmf = io.XDMFFile(
            self.msh.comm,
            os.path.join(cfg.result_dir, cfg.result_filename),
            "w",
        )
        xdmf.write_mesh(self.msh)

        for it in range(cfg.max_iterations):
            rho_fn, mu_fn, lmbda_fn = self._compute_density_response(phi)
            u = self.compute_displacement(mu_fn, lmbda_fn)
            beta = self._compute_nodal_update_signal(rho_fn, u)
            target_vf = self._target_volume_fraction(it + 1)
            phi_new = self._ode_backend.update(
                design_field=phi,
                objective=ObjectiveResult(value=None, gradient=beta),
                target_volume_fraction=target_vf,
            )
            phi_new = self._apply_regularization(phi_new, it + 1)
            self.log_epoch(
                xdmf=xdmf,
                progress_bar=progress_bar,
                iter_num=it,
                phi_fn=phi_new,
                rho_fn=rho_fn,
                u_fn=u,
                target_volume_fraction=target_vf,
            )
            phi.x.array[:] = phi_new.x.array
            phi.x.scatter_forward()
            objective_history.append(self.history.strain_energies[-1])
            if self._has_converged(objective_history, it + 1):
                print("Convergence achieved.")
                break

        progress_bar.close()
        xdmf.close()
        if cfg.write_csv_log:
            self.history.save_csv(os.path.join(cfg.result_dir, cfg.history_filename))
        self.post_processing(
            phi=phi,
            rho=rho_fn,
        )
        self.phi = phi
        return phi

    def log_epoch(
            self,
            *,
            xdmf,
            progress_bar,
            iter_num: int,
            phi_fn: fem.Function,
            rho_fn: fem.Function,
            u_fn: fem.Function,
            target_volume_fraction: float,
    ) -> None:
        r"""Record one ODE-LSM epoch, including both density and level-set fields."""
        cfg = self.config
        phi_fn.name = "phi"
        rho_fn.name = "rho"
        if cfg.save_all_iterations or iter_num == 0:
            if iter_num % max(cfg.save_frequency, 1) == 0:
                xdmf.write_function(phi_fn, iter_num)
                xdmf.write_function(rho_fn, iter_num)

        vf_current = volume_fraction_phi(self.msh, phi_fn, elem_mask=self.design_mask)
        rho_penalized = self._penalized_density_field(rho_fn)
        E_eps = assemble_scalar(
            fem.form(
                effective_strain_energy(
                    self.mat.mu,
                    self.mat.lmbda,
                    rho_penalized,
                    u_fn,
                    u_fn,
                )
            )
        )

        now = time.perf_counter()
        delta_t = now - self.timer
        self.timer = now
        self.history.add_iteration(
            iter_num=iter_num + 1,
            vol_frac=vf_current,
            strain_energy=E_eps,
            delta_t=delta_t,
            target_gradient=target_volume_fraction,
            avg_material_move=float(np.mean(rho_fn.x.array[self.design_mask])),
            lagrange_multiplier=self._ode_backend.last_lambda,
            nodal_volume_fraction=self._ode_backend.last_volume_fraction,
            rho_snapshot=rho_fn.x.array.copy(),
            phi_snapshot=phi_fn.x.array.copy(),
            consist_compliance=self._last_consist_compliance,
        )

        if iter_num % max(cfg.save_frequency, 1) == 0 and cfg.save_levelset_image:
            topology, cell_types, geometry = plot.vtk_mesh(self.msh)
            grid = pv.UnstructuredGrid(topology, cell_types, geometry)
            grid["phi"] = phi_fn.x.array.real
            plotter = pv.Plotter(off_screen=True)
            contour = grid.contour([0.0])
            if contour.n_points > 0:
                plotter.add_mesh(contour, color="white")
            else:
                plotter.add_mesh(grid, scalars="phi", cmap="coolwarm", show_edges=True)
            plotter.view_xy()
            plotter.set_background("black")
            plotter.screenshot(os.path.join(cfg.result_dir, f"iter_{iter_num:04d}.png"))
            plotter.close()

        progress_bar.set_postfix({
            "Volume": f"{vf_current:.4f}",
            "Target": f"{target_volume_fraction:.4f}",
            "Energy": f"{E_eps:.4e}",
            "Lambda": f"{self._ode_backend.last_lambda:.3e}" if self._ode_backend.last_lambda is not None else "None",
            "DeltaT": f"{delta_t:.2f}s",
        })
        progress_bar.update(1)

    def post_processing(
            self,
            phi: fem.Function,
            rho: fem.Function,
    ) -> None:
        r"""Backward-compatible wrapper for epoch logging."""
        comm = self.msh.comm
        if comm.size > 1:
            phi_all = comm.gather(phi.x.array.copy(), root=0)
            if comm.rank != 0:
                return
            final_result = ODELSMResult(
                phi=np.concatenate(phi_all),
                rho=rho.x.array.copy(),
                solid_frac=float(np.mean(np.concatenate(phi_all)[self.nodal_mask] > 0)),
            )
        else: 
            final_result = ODELSMResult(
                phi=phi.x.array.copy(),
                rho=rho.x.array.copy(),
                solid_frac=float(np.mean(phi.x.array[self.nodal_mask] > 0)),
            )
        if self.config.store_best_result and comm.size == 1:
            best_path = os.path.join(self.config.result_dir, self.config.best_result_filename)
            np.save(best_path, final_result, allow_pickle=True)
        self._save_final_density_plot()