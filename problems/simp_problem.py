from pathlib import Path
from typing import Any, Callable, Literal

from dolfinx import fem, mesh, io
import numpy as np
from abc import abstractmethod, ABC
import ufl
import time
from dataclasses import dataclass
from tqdm import tqdm

from cellgen.optim import OptimizationHistory
from cellgen.backend.optim_backend_mma import MMADensityBackend
from cellgen.interfaces import DensityDisplacementInterface
from cellgen.filters import DistanceBasedFilter, ProjectionFilter
from cellgen.materials import MaterialProperty
from cellgen.mechanics import strain, stress_e, effective_lame_params
from cellgen.metrics import mnd
from cellgen.postprocessing import consist_density
from cellgen.plot import save_threshold_contour_2d
from cellgen.backend import OCBackendConfig, OCBackend, DensityTypeBackend, ObjectiveResult, MMAConfig
from cellgen.utils import element_volumes, min_mesh_size

@dataclass
class SIMPOptimProblemConfig:
    vol_frac: float
    max_iterations: int = 100
    result_dir: str = "./simp_results"
    result_filename: str = "simp_result.xdmf"
    history_filename: str = "simp_history.csv"
    store_density_results: bool = False
    density_results_filename: str = "simp_density.npy"
    save_result_plot: bool = False
    result_plot: str = "simp_result.png"
    write_xdmf: bool = True
    progress_bar: bool = True
    penalty: float = 3.0
    filter_radius: float = 3.0
    rho_min: float = 1e-3
    rho_max: float = 1.0

    proj_beta: float = 4.0
    use_proj_filter: bool = False
    backend: str = "oc"
    oc_method: Literal["bisection"] = "bisection"
    enable_early_stop: bool = False
    mma_asyinit: float = 0.5
    mma_asydecr: float = 0.7
    mma_max_subproblem_iter: int = 50
    mma_pdip_tol: float = 1e-3
    mma_move: float = 0.1
    mma_auxiliary_penalty: float = 1e6
    mma_auxiliary_penalty_sq: float = 1.0
    mma_log_constraint: bool = False

    compute_consist_compliance: bool = False    # compute a consist compliance at each step and report it in history, used for compare different methods

class SIMPOptimProblem(
    ABC,
    DensityDisplacementInterface,
):
    """
    Container for SIMP optimization problem data.
    """
    def __init__(
        self,
        mat: MaterialProperty,
        msh: mesh.Mesh,
        V0: fem.FunctionSpace,
        config: SIMPOptimProblemConfig,
        design_mask: np.ndarray | None = None,
    ):
        self.mat = mat
        self.msh = msh
        self.elem_vols = element_volumes(self.msh)
        self.tot_volume = np.sum(self.elem_vols)
        self.h_min = min_mesh_size(msh)
        self.V0 = V0
        self.rho_min = config.rho_min
        self.rho_max = config.rho_max
        self.lmbda, self.mu = mat.lmbda, mat.mu
        self.dist_filter = DistanceBasedFilter(msh, rmin=config.filter_radius * self.h_min, p=1.0)
        self.proj_filter = ProjectionFilter(beta=config.proj_beta) if config.use_proj_filter else None

        self.config = config
        self.history = OptimizationHistory()
        self.design_mask = design_mask.astype(bool) if design_mask is not None else np.ones(len(self.elem_vols), dtype=bool)

        self.backend = self._initialize_backend(config.backend)

        self._consist_compliance_filter = DistanceBasedFilter(msh, rmin=1.5 * self.h_min, p=1.0) if config.compute_consist_compliance else None
        self._last_consist_compliance = None

    def initialize_density(self) -> fem.Function:
        """
        initialize density and design domain (by default, initialize all the elements without the design mask as 0)

        Override this method if you want to specify a custom initial density or design domain.

        Design region: initialized to vol_frac
        Non-design regions: initialized based on non_design_density dict
        """
        rho = fem.Function(self.V0)
        design_domain = self.design_mask  # By default, all elements are designable
        # The configured volume fraction is global. If only a proportion of
        # the domain is designable and the remainder is void, the design
        # elements must start at vol_frac / design_proportion.
        rho.x.array[:] = 0.0
        design_volume = float(np.sum(self.elem_vols[design_domain]))
        if design_volume <= 0.0:
            raise ValueError("design region must have positive volume")
        design_proportion = design_volume / float(self.tot_volume)
        initial_density = self.config.vol_frac / design_proportion
        if not self.rho_min <= initial_density <= self.rho_max:
            raise ValueError(
                "global volume fraction cannot be represented by the selected "
                f"design proportion: initial density={initial_density:.6f}"
            )
        rho.x.array[design_domain] = initial_density
        rho.x.scatter_forward()
        return rho

    def _save_density_results(self, rho: fem.Function) -> None:
        cfg = self.config
        if not cfg.store_density_results:
            return
        rho.x.scatter_forward()
        rho_local = rho.x.array.copy()
        output_path = Path(cfg.result_dir) / cfg.density_results_filename
        comm = self.msh.comm
        if comm.size > 1:
            rho_all = comm.gather(rho_local, root=0)
            if comm.rank == 0:
                rho_global = np.concatenate(rho_all)
                np.save(output_path, rho_global)
        else:
            np.save(output_path, rho_local)

    @abstractmethod
    def compute_displacement(self, mu: Any, lmbda: Any) -> fem.Function:
        """
        Placeholder for displacement computation method.
        
        lmbda is the effective Lamé first parameter function.
        mu is the effective Lamé second parameter function.
        """
        raise NotImplementedError("Subclasses must implement compute_displacement method.")

    def _get_lame_params(self, rho: np.ndarray) -> tuple[fem.Function, fem.Function]:
        cfg = self.config
        assert self.mat.E is not None and self.mat.nu is not None, "lack elastic parameters"
        mu, lmbda = effective_lame_params(
            E=self.mat.E, nu=self.mat.nu, rho=rho, penalty=cfg.penalty, rho_min=cfg.rho_min,
            rho_max=cfg.rho_max,
        )
        mu_func, lmbda_func = fem.Function(self.V0), fem.Function(self.V0)
        mu_func.x.array[:] = mu
        lmbda_func.x.array[:] = lmbda
        mu_func.x.scatter_forward()
        lmbda_func.x.scatter_forward()
        return mu_func, lmbda_func

    def compute_sensitivity(self, rho: np.ndarray, u: fem.Function) -> tuple[np.ndarray, np.ndarray]:
        """
        OPTIMIZED: Compute sensitivity using direct array operations

        Compute compliance density
        """
        cfg = self.config
        epsilon = strain(u)
        sigma_u0  = stress_e(self.mu, self.lmbda, epsilon)
        v = ufl.TestFunction(self.V0)

        #  E_{ijkl}^0 \epsilon_{ij} \epsilon_{kl}  = u^T K_0 u
        J_expr = ufl.inner(sigma_u0, epsilon) * v * ufl.dx
        J_i = fem.assemble_vector(fem.form(J_expr))
        J_cell = J_i.array
        J_avg = J_cell / self.elem_vols

        # compute : rho^p * u^T K_0 u
        rho_p = self.config.rho_min + (1.0 - self.config.rho_min) * rho ** self.config.penalty
        J_cell_penalized = rho_p * J_cell

        # REMOVED: scatter_reverse() - not needed since we use array directly
        # Compute sensitivity dc/drho using pre-computed constants
        dJ_drho = -cfg.penalty * (1.0 - cfg.rho_min) * rho ** (cfg.penalty - 1.0) * J_avg
        return J_cell_penalized, dJ_drho

    def filter_density(self, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        design_mask = self.design_mask
        rho_filtered = self.dist_filter.apply(rho, design_mask=design_mask) if (self.dist_filter is not None) else rho
        if self.proj_filter is not None:
            rho_proj, proj_factor = self.proj_filter.apply(rho_filtered)
        else:
            rho_proj = rho_filtered
            proj_factor = np.ones_like(rho)
        return rho_filtered, rho_proj, proj_factor

    def optim_target(self, rho: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """
        resolved double-filtering problem in the rho (only apply dist filter on sensitivity)

        Apply the filter both in the rho and sensitivity
        :param rho:
        :return:
        """
        self._update_consist_compliance(rho) 
        rho_filtered, rho_proj, factor = self.filter_density(rho)
        mu, lmbda = self._get_lame_params(rho_proj)
        u: fem.Function = self.compute_displacement(mu, lmbda)

        c_i, dc_drho = self.compute_sensitivity(rho_proj, u)
        dc_drho_filtered = (
            self.dist_filter.apply(dc_drho, design_mask=self.design_mask)
            if self.dist_filter is not None
            else dc_drho
        )
        dc_drho_filtered[~self.design_mask] = 0.0  # zero sensitivity outside design region
        dc_drho_real = dc_drho_filtered * factor # chain rule for projection
        obj = np.sum(c_i)

        return rho_filtered, float(obj), dc_drho_real
    
    def _update_consist_compliance(self, rho: np.ndarray) :
        if not self.config.compute_consist_compliance or self._consist_compliance_filter is None:
            return 
        rho_filtered = consist_density(
            rho, 
            vol_frac=self.config.vol_frac,
            density_filter=self._consist_compliance_filter,
            filter_type="pf", 
            design_mask=self.design_mask
        )
        mu, lmbda = self._get_lame_params(rho_filtered)
        u: fem.Function = self.compute_displacement(mu, lmbda)
        c_i, _ = self.compute_sensitivity(rho_filtered, u) 
        self._last_consist_compliance = np.sum(c_i)
        
    def _initialize_backend(self, backend_name: str) -> DensityTypeBackend:
        if backend_name == "oc":
            oc_config = OCBackendConfig.from_problem_config(self.config)
            return OCBackend(cfg=oc_config, elem_vols=self.elem_vols[self.design_mask])
        elif backend_name == "mma":
            mma_cfg = MMAConfig.from_problem_config(self.config)
            return MMADensityBackend(
                elem_vols=self.elem_vols[self.design_mask],
                vf=self.config.vol_frac,
                cfg=mma_cfg,
            )
        else:
            raise ValueError(f"Unknown optimization backend: {backend_name}, use 'oc' or 'mma'.")

    def solve(
        self,
        on_epoch: Callable[[int, fem.Function, float], None] | None = None,
    ) -> fem.Function:
        """
        Solve optimization with design domain constraints.
        """
        # initialize density
        cfg = self.config
        rho = self.initialize_density()

        # Pre-compute constant volume for design region
        design_mask = self.design_mask
        design_volume_total = np.sum(self.elem_vols[design_mask])

        pbar = tqdm(
            range(cfg.max_iterations),
            desc="Optimization",
            ncols=100,
            disable=not cfg.progress_bar,
        )
        Path(cfg.result_dir).mkdir(parents=True, exist_ok=True)
        result_path = Path(cfg.result_dir) / cfg.result_filename

        # start optimization
        xdmf_context = io.XDMFFile(self.msh.comm, result_path, "w") if cfg.write_xdmf else None
        try:
            if xdmf_context is not None:
                xdmf_context.write_mesh(self.msh)
                xdmf_context.write_function(rho, 0)
            for it in pbar:
                t0 = time.perf_counter()
                # Compute change only in design region
                rho_filtered, obj, dc_drho_filtered = self.optim_target(rho.x.array)
                if on_epoch is not None:
                    on_epoch(it, rho, float(obj))
                rho_new_design = self.backend.update(
                    design_field=rho_filtered[design_mask],
                    objective=ObjectiveResult(
                        value=obj,
                        gradient=dc_drho_filtered[design_mask],
                    )
                )
                rho_new_arr = rho_filtered[:]
                rho_new_arr[design_mask] = rho_new_design
                change = np.max(np.abs(rho_new_arr[design_mask] - rho.x.array[design_mask]))
                if change < 1e-4 and self.config.enable_early_stop:
                    pbar.close()
                    # only print information when the progress bar is enabled.
                    if self.config.progress_bar:
                        print(f"\nSolution Converged after {it+1} iterations.")
                    break
                rho.x.array[:] = rho_new_arr

                # Compute volume fraction (cheap operation)
                rho_array = rho.x.array
                volume_frac = np.dot(rho_array[design_mask], self.elem_vols[design_mask]) / design_volume_total

                # Compute expensive metrics every 5 iterations
                mnd_val = mnd(rho, rho_min=self.rho_min, rho_max=self.rho_max)
                rho_mean = rho_array[design_mask].mean()
                iter_time = time.perf_counter() - t0
                pbar.set_postfix({
                    'J': f'{obj:.3e}',
                    'Vol': f'{volume_frac:.3f}',
                    'MND': f'{mnd_val:.3f}',
                    'ρ_mean': f'{rho_mean:.3f}',
                    'Δ': f'{change:.1e}',
                    't': f'{iter_time:.2f}s'
                })
                self.history.add_iteration(
                    vol_frac=volume_frac,
                    iter_num=it + 1,
                    strain_energy=obj,
                    mnd=mnd_val,
                    delta_t=iter_time,
                    consist_compliance=self._last_consist_compliance,  # report 0 if not computed
                )
                if xdmf_context is not None:
                    rho.x.scatter_forward()
                    xdmf_context.write_function(rho, it + 1)
            pbar.close()
        finally:
            if xdmf_context is not None:
                xdmf_context.close()

        history_path = Path(cfg.result_dir) / cfg.history_filename
        self.history.save_csv(str(history_path))
        self._save_density_results(rho)
        if cfg.save_result_plot and self.msh.comm.size == 1:
            rho.x.scatter_forward()
            _, obj_final, _ = self.optim_target(rho.x.array)
            solid_frac = float(np.mean(rho.x.array[self.design_mask] > 0.5))
            title = f"J={obj_final:.4e}\nsolid={solid_frac:.3f}"
            plot_path = Path(cfg.result_dir) / cfg.result_plot
            save_threshold_contour_2d(
                msh=self.msh,
                values=rho.x.array,
                threshold=0.5,
                title=title,
                data_type="cell",
                output_path=plot_path,
            )
        return rho
    
    # =================================== OPTIONAL  ============================
    # def nlspace_solve(self, filename="simp_result_nlspace.xdmf"):
    #     r"""
    #     Solve the SIMP topology optimization problem using the nullspace optimizer.
    #
    #     Problem posed to the nullspace solver
    #     --------------------------------------
    #     - Objective  J(x) = global compliance  Σ_e E_eff(\rho_e) · ∫_e \sigma:\epsilon dΩ
    #     - Equality   G(x) = \sum_e \rho_e v_e / V_design - vol_frac = 0
    #     - Box bounds  \rho_min ≤ x_e ≤ \rho_max   (enforced in ``retract``)
    #
    #     Returns
    #     -------
    #     rho : fem.Function
    #         Optimised density field on the full mesh.
    #     """
    #     rho, design_mask = self.initialize_density()
    #     rho_array = rho.x.array[:]
    #     parent = self
    #     design: np.ndarray = (
    #         design_mask
    #         if design_mask is not None
    #         else np.ones(len(parent.elem_vols), dtype=bool)
    #     )
    #
    #     # all arithmetic inside TopoOptimizer uses these
    #     vols_design: np.ndarray = parent.elem_vols[design].copy()  # (n_design,)
    #     vol_total: float = vols_design.sum()
    #
    #     # Open XDMF here so accept() can close over it
    #     xdmf = io.XDMFFile(MPI.COMM_WORLD, filename, "w")
    #     xdmf.write_mesh(parent.msh)
    #
    #     class TopoOptimizer(EuclideanOptimizable):
    #         def __init__(self):
    #             self._cached_x = None
    #             self._energy = None
    #             self._sensitivity_vec = None
    #
    #         def x0(self):
    #             return rho_array
    #
    #         def compute_energy_density(self, x):
    #             # Only recompute if x changed
    #             if not np.array_equal(x, self._cached_x):
    #                 x_phys = x  # Filter density for physics
    #                 _, J, dJ_drho = parent.optim_target(x_phys)
    #                 self._energy = J
    #                 self._sensitivity_vec = dJ_drho
    #             return self._energy, self._sensitivity_vec
    #
    #         def J(self, x):
    #             obj, _ = self.compute_energy_density(x)
    #             return obj
    #
    #         def dJ(self, x):
    #             """
    #             Compute dJ/drho (return 1D array)
    #             :param x:
    #             :return:
    #             """
    #             _, dJ_drho = self.compute_energy_density(x)
    #             return dJ_drho
    #
    #         def G(self, x):
    #             cfg = parent.config
    #             return [float(np.dot(x, vols_design)) / vol_total - cfg.vol_frac]
    #
    #         def dG(self, x):
    #             """
    #             Return the 1D array
    #             :param x:
    #             :return:
    #             """
    #             return (vols_design / vol_total).reshape(-1)
    #
    #         def retract(self, x, dx):
    #             x_new = x + dx
    #             np.clip(x_new, parent.rho_min, parent.rho_max, out=x_new)
    #             return x_new
    #
    #         def accept(self, params, results):
    #             x  = results["x"][-1]
    #             it = results["it"][-1]
    #             # Sync back into the shared fem.Function
    #             rho.x.array[design]  = x
    #             rho.x.array[~design] = parent.rho_max
    #             rho.x.scatter_forward()
    #             xdmf.write_function(rho, it)   # it is the timestep
    #     try:
    #         optimizer = TopoOptimizer()
    #         result = nlspace_solve(
    #             optimizer, params={
    #             "dt":                      1.0,
    #             "alphaJ":                  1.0,
    #             "alphaC":                  1.0,
    #             "maxit":                   parent.config.max_iterations,
    #             "maxtrials":               3,
    #             "itnormalisation":         30,
    #             "normalize_tol":           -1,
    #             "save_only_N_iterations":  10,
    #             "save_only_Q_constraints": 5,
    #             "qp_solver":               "qpalm",
    #             "tol_qp":                  1e-9,
    #             "show_progress_qp":        0,
    #             "tol_finite_diff":         1e8,   # disable built-in FD check
    #         })
    #     finally:
    #         xdmf.close()
    #
    #     rho_arr_sol = result['x'][-1]
    #     rho.x.array[design]  = rho_arr_sol
    #     rho.x.array[~design] = parent.rho_max
    #     rho.x.scatter_forward()
    #     return rho
