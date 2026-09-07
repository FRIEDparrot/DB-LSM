import time
from pathlib import Path

import ufl
from dolfinx import fem, mesh, io
import numpy as np
from abc import ABC, abstractmethod
from typing import Callable, Literal
from dataclasses import dataclass

from cellgen import MaterialProperty
from cellgen.mechanics import stress_e, strain, effective_lame_params
from cellgen.sdf import normalize_levelset
from cellgen.plot import save_levelset_contour_2d

from cellgen.backend import (
    OCBackendConfig, OCBackend,
    DensityTypeBackend,
    MMAConfig,
    MMABridgedBackend,
    LevelSetTypeBackend, LSMBackendConfig, LSMBackend,
    ODELSMBackend, ODELSMBackendConfig,
    ObjectiveResult, MMADensityBackend, DensityBridgedTypeBackend
)
from cellgen.drivers import (
    DensityLSMDriver,
    DensityLSMDriverConfig,
    DensityLSMConfigProtocol,
    DensityLSMProblemProtocol,
    DensityLSMOptimTargetResult,
)
from cellgen.interfaces import (
    DensityDisplacementInterface,
)
from cellgen.optim import OptimizationHistory
from cellgen.top import (
    level_set_to_density,
    ForwardCastResult
)
from cellgen.filters import (
    DistanceBasedFilter,
    ThresholdProjectionFilter,
    HelmholtzFilter,
    AllenCahnFilter,
)
from cellgen.postprocessing import (
    consist_density
)
from cellgen.utils import (
    min_mesh_size,
    element_volumes,
    node_mask_from_elem_mask,
    volume_fraction_phi,
)
from cellgen.metrics import gsr, mnd
from cellgen.schedulers.density_lsm_scheduler import (
    DensityLSMScheduler,
    DensityLSMSchedulerConfig,
    SchedulerStage,
    UpdateStepType,
)
from tqdm import tqdm

r"""
Topology optimization using Level-set method with density-based updating 
    strategy for better hole searching and faster convergence.

We use the research similar to the topCut implement

    .. seealso::
    
      https://doi.org/10.1007/s00158-020-02527-1 
"""

DENSITY_BACKEND_TYPE = Literal["oc", "mma", "mma-bridged"]
LSM_BACKEND_TYPE = Literal["lsm", "odelsm"]

@dataclass
class DensityLSMProblemConfig(DensityLSMConfigProtocol):
    """
    Configuration for the density-level-set optimization problem.
    """
    vol_frac: float  # this must be set by user, as it controls the volume constraint
    history_filename: str = "history.csv"
    result_dir: str = "density_lsm_optim_results/"
    result_filename: str = "density_lsm_optim.xdmf"
    store_best_result: bool = False
    start_best_sample_iter: int = 10     # start to sample the best solution after n iteration on level-set stage begins
    best_sample_vf_tol: float = 0.025     # sample should satisfy the vf tolerance 
    best_result_filename: str = "dblsm_best_result.npy"
    save_best_result_plot: bool = False
    best_result_plot: str = "dblsm_best_result.png"
    norm_factor: float = 5.0  # factor to control the normalization of level-set function
    strict_boundary_mask: bool = False   # fixed phi near the boundary
    write_displacement: bool = False # whether to write the displacement field to xdmf for visualization
    write_xdmf: bool = True  # whether to write per-iteration XDMF/HDF5 result fields
    progress_bar: bool = True  # whether to show the per-iteration progress bar

    # use approximate sensitivity will reduce time cost
    use_approx_shape_sens: bool = False         # whether to use the approximated shape sensitivity (beta) for level-set updating
    compute_consist_compliance: bool = False    # compute a consist compliance at each step and report it in history, used for compare different methods

    # ====================== filter settings  ======================
    apply_density_filter: bool = True
    density_filter_radius: float = 1.5   # set higher (3.0) for MBB optimization
    apply_proj_filter: bool = True
    proj_filter_beta: float = 5.0
    apply_sensitivity_filter: bool = True
    sensitivity_filter_radius: float = 2.0
    sensitivity_filter_p: float = 1.25
    apply_helmholtz_filter: bool = False
    helmholtz_filter_alpha: float = 0.1
    apply_allen_chain_filter: bool = True
    allen_chain_filter_epsilon_scale: float = 0.6
    allen_chain_filter_mobility: float = 1.0
    allen_chain_filter_dt: float = 0.1
    allen_chain_filter_steps: int = 1

    # ======== scheduler configurations part, for the configuration of schedule ===========
    # .. seealso::
    #     Module cellgen.schedulers.density_lsm_scheduler.DensityLSMSchedulerConfig
    # =====================================================================================
    max_iterations: int = 100
    use_HJ_steps: bool = True
    density_reinit_interval: int = 10
    level_set_reinit_interval: int = 3
    density_iteration_prop: float = 0.30  # stage-1 proportion
    heuristic_prop: float = 0.35  # stage-2 proportion
    plateau_window: int = 10
    plateau_mean_threshold: float = 5.0e-3  # mean |ΔJ|/|J| threshold
    plateau_cv_threshold: float = 0.10  # coefficient of variation threshold on J
    plateau_eps: float = 1.0e-12  # used for ensure the minimal target value
    min_plateau_interval: int = 5  # min epochs between plateau-driven actions
    stop_plateau_count: int = 20  # successive level-set plateaus required for early stopping
    # beta scheduling (driver reads these knobs)
    beta_init: float = 8.0
    beta_second: float = 100.0
    beta_max: float = 100.0
    beta_rollback_factor: float = 0.85

    cv_shrink_streak: int = 4

    # =========== Density optimization backend configuration, for backend configs ============
    # .. seealso::
    #     Module cellgen.optim.optim_backend_oc.OCBackendConfig
    # ========================================================================================
    penalty: float = 3.0
    backend_type: DENSITY_BACKEND_TYPE = "mma-bridged"  # default backend
    rho_min: float = 1e-3
    rho_max: float = 1.0   # max density, prevent level-set remapping issue
    # MMA backend controls (used by both "mma" and "mma-bridged" backends)
    mma_asyinit: float = 0.5
    mma_asydecr: float = 0.7
    mma_max_subproblem_iter: int = 50
    mma_pdip_tol: float = 1e-3
    mma_move: float = 0.1
    mma_auxiliary_penalty: float = 1e6
    mma_auxiliary_penalty_sq: float = 1.0
    mma_log_constraint: bool = False

    lsm_backend_type: LSM_BACKEND_TYPE = "lsm"   # "lsm" or "odelsm"
    # velocity / smoothing controls (mirrored from level-set config)
    mu_lsm: float = 0.1
    use_hilbertian_extension: bool = True
    velocity_factor: float = 1.0
    volume_penalty: float = 10.0

    # odelsm backend config
    odelsm_dt : float = 0.01
    odelsm_lagrange_lower: float = -1.0e3
    odelsm_lagrange_upper: float = 1.0e3
    odelsm_volume_tolerance: float = 1.0e-3
    odelsm_max_bisection_iter: int = 100
    odelsm_lagrange_tolerance: float = 1.0e-12

@dataclass
class DensityLSMBestResult:
    J: float
    phi: np.ndarray
    rho: np.ndarray
    mnd: float
    solid_frac: float
    target_vol_frac: float
    step_type: UpdateStepType
    iter_num: int


class DensityLSMOptimProblem(
    ABC,
    DensityDisplacementInterface,
    DensityLSMProblemProtocol,
):
    def __init__(self,
                 mat: MaterialProperty,
                 msh: mesh.Mesh,
                 V0: fem.FunctionSpace,
                 V1: fem.FunctionSpace,
                 phi0: fem.Function,
                 config: DensityLSMProblemConfig = None,
                 design_mask: np.ndarray | None = None):
        """
        Level set optimization with density-based strategy.

        :param msh:
        :param phi0:
        :param V0: function space for density, DG0 space
        :param V1: function space for level-set function, typically CG1 space
        :param config: configures for the problem solver
        :param design_mask: boolean mask of cells
        """
        if config is None:
            config = DensityLSMProblemConfig()

        self.config: DensityLSMProblemConfig = config
        self.mat = mat
        self.msh = msh
        self.V0 = V0
        self.V1 = V1
        self.h_min = min_mesh_size(msh)

        self.penalty = config.penalty
        self.density_filter = DistanceBasedFilter(
            msh=msh, rmin=config.density_filter_radius * self.h_min, p=1.0,
            filter_type="element",
        ) if config.apply_density_filter else None
        self._initialize_filters()
        self.Delta = 1.5 * self.h_min
        self.elem_vols = element_volumes(msh=self.msh)

        # create the design mask on both density field and level set field.
        self.elem_mask = np.ones_like(self.elem_vols, dtype=bool) if design_mask is None else design_mask.astype(bool)
        self.nodal_mask = node_mask_from_elem_mask(V1=V1, elem_mask=self.elem_mask, strict=config.strict_boundary_mask) # fix boundary phi to avoid
        self.phi0 = normalize_levelset(phi0, h_min=self.h_min, factor=config.norm_factor, nodal_mask=self.nodal_mask)
        self.phi = self.phi0.copy()  # copy an exact function
        self.phi0.x.array[~self.nodal_mask] = phi0.x.array[~self.nodal_mask]     # -1 in void region, 1 in solid region
        self.mask_func = fem.Function(self.V0, name="elem_mask")
        self.mask_func.x.array[:] = self.elem_mask

        self.optim_history = OptimizationHistory()
        self._prev_interface_area: float | None = None
        self._on_epoch = None
        self.best_result: DensityLSMBestResult | None = None
        self._level_set_steps: int = 0

        # backend-specific configuration
        self.oc_backend_config: OCBackendConfig | None = None

        self.density_backend: DensityTypeBackend | None = None
        self.density_bridged_backend: DensityBridgedTypeBackend | None = None
        self._build_density_backend()
        self.levelset_backend: LevelSetTypeBackend = self._build_levelset_backend()
        self.scheduler: DensityLSMScheduler = self._build_scheduler()
        self._xdmf: io.XDMFFile | None = None
        self.progress_bar = tqdm(
            iterable=range(config.max_iterations),
            desc="Optimizing",
            unit="iter",
            disable=not config.progress_bar,
        )
        self._last_displacement: fem.Function | None = None

        self._consist_compliance_filter = DistanceBasedFilter(msh, rmin=1.5 * self.h_min, p=1.0) if config.compute_consist_compliance else None
        self._last_consist_compliance = None

    @abstractmethod
    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        """
        Compute the displacement field based on the current density field
        :return:
        """
        raise NotImplementedError("compute_displacement method must be implemented by subclass")

    def _initialize_filters(self):
        config = self.config
        self.proj_filter = ThresholdProjectionFilter(
            beta=self.config.proj_filter_beta,
            eta=config.vol_frac,
        ) if config.apply_proj_filter else None
        self.sensitivity_filter = DistanceBasedFilter(
            msh=self.msh,
            rmin=config.sensitivity_filter_radius * self.h_min,
            p=config.sensitivity_filter_p,
            filter_type="node",
        ) if config.apply_sensitivity_filter else None
        self.helmholtz_filter = HelmholtzFilter(
            V=self.V1,
            h_min=self.h_min,
            alpha=config.helmholtz_filter_alpha,
        ) if config.apply_helmholtz_filter else None
        self.allen_chain_filter = AllenCahnFilter(
            V=self.V1,
            h_min=self.h_min,
            epsilon_scale=config.allen_chain_filter_epsilon_scale,
            mobility=config.allen_chain_filter_mobility,
            dt=config.allen_chain_filter_dt,
            steps=config.allen_chain_filter_steps,
        ) if config.apply_allen_chain_filter else None

    def _update_consist_compliance(self, rho: np.ndarray) :
        if not self.config.compute_consist_compliance or self._consist_compliance_filter is None:
            return 
        rho_filtered = consist_density(
            rho, 
            vol_frac=self.config.vol_frac,
            density_filter=self._consist_compliance_filter,
            filter_type="pf", 
            design_mask=self.elem_mask,
        )
        mu, lmbda = effective_lame_params(
            self.mat.E, self.mat.nu, rho_filtered, 
            rho_min=self.config.rho_min, rho_max=self.config.rho_max, 
            penalty=self.penalty
        )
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

    def _build_density_backend(self) -> None:
        cfg = self.config
        if cfg.backend_type == "oc":
            oc_cfg = OCBackendConfig.from_problem_config(cfg)
            if oc_cfg is None:
                raise ValueError("OC backend config not initialized.")
            self.density_backend=OCBackend(
                cfg=oc_cfg,
                elem_vols=self.elem_vols[self.elem_mask],
            )
        elif cfg.backend_type == "mma":
            mma_cfg = MMAConfig.from_problem_config(cfg)
            self.density_backend = MMADensityBackend(
                elem_vols=self.elem_vols[self.elem_mask],
                vf=cfg.vol_frac,
                cfg=mma_cfg,
            )
        elif cfg.backend_type == "mma-bridged":
            mma_cfg = MMAConfig.from_problem_config(cfg)
            self.density_bridged_backend = MMABridgedBackend(
                vols=self.elem_vols[self.elem_mask],
                vf=cfg.vol_frac,
                cfg=mma_cfg,
            )
        else:
            raise NotImplementedError(f"Backend {cfg.backend_type} not implemented yet")

    def _build_levelset_backend(self) -> LevelSetTypeBackend:
        cfg = self.config
        if cfg.lsm_backend_type == "lsm":
            lsm_backend_config: LSMBackendConfig = LSMBackendConfig.from_problem_config(cfg)
            
            return LSMBackend(
                cfg=lsm_backend_config,
                msh=self.msh,
                V_phi=self.V1,
                V_beta=self.V0,
                h_min=self.h_min,
                Delta=self.Delta,
                nodal_mask=self.nodal_mask,
                elem_mask=self.elem_mask,
            )
        elif cfg.lsm_backend_type == "odelsm":
            if self.config.level_set_reinit_interval != 1:
                print("Warning: for ODELSM backend, it's recommended to set level_set_reinit_interval to 1.")

            odelsm_backend_config: ODELSMBackendConfig = ODELSMBackendConfig.from_problem_config(cfg)
            return ODELSMBackend(
                cfg=odelsm_backend_config,
                V1=self.V1,
                nodal_mask=self.nodal_mask,
            )
        else:
            raise NotImplementedError(f"Level-set backend {cfg.lsm_backend_type} not implemented yet")

    def _build_scheduler(self) -> DensityLSMScheduler:
        scheduler_config = DensityLSMSchedulerConfig.from_problem_config(self.config)
        return DensityLSMScheduler(scheduler_config)

    def forward_cast(self, phi: fem.Function) -> ForwardCastResult:
        """
        Cast level-set function to density function
        :param phi:
        :return:
        """
        cfg = self.config
        # for nodal_mask place, we need to cast it using fixed heaviside function
        return level_set_to_density(
            phi,
            V_rho=self.V0,
            vol_frac=cfg.vol_frac,
            beta=self.scheduler.get_beta(),
            elem_mask=self.elem_mask,
            rho_min=cfg.rho_min,
            rho_max=cfg.rho_max,
        )

    def filter_density(self, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rho_filtered = (
            self.density_filter.apply(rho, design_mask=self.elem_mask)
            if self.density_filter is not None
            else rho
        )
        if self.proj_filter is not None:
            rho_proj, drho_p_drho_f = self.proj_filter.apply(rho_filtered)
        else:
            rho_proj = rho_filtered
            drho_p_drho_f = np.ones_like(rho_proj)
        return rho_filtered, rho_proj, drho_p_drho_f

    def optim_target(
            self,
            rho: np.ndarray,
            return_sens: bool = True,
    ) -> DensityLSMOptimTargetResult:
        r"""
        Compute the objective in density domain
        .. math::
            \min_{\phi} C (\rho (\phi), u(\rho(\phi))) = \int_{\Omega} \sigma(\overline{\rho}, u(\overline{\rho})) : \epsilon (u(\overline{\rho})) d\Omega

        strain energy density :

        .. note::
            we still need to :
                1. apply the proj at the hole region, while
                2. not apply the distance filter in the non-design region

        .. math::
            \begin{aligned}
            &  c = \int_{\Omega} \sigma : \epsilon d\Omega = \int_{\Omega} J d\Omega \\
            &  J = u^{T} K_{0, u} u = \sigma : \epsilon \\
            & \frac{ \partial c(\rho) }{ \partial \rho_{i} } = -  u^{T} \frac{ \partial K }{ \partial u } u  = -  p \rho_{i}^{p-1} J
            \end{aligned}
        :param rho: density function in the design domain, typically in DG0 space
        :param return_sens:
        :return:
            1. rho_filtered : filtered density
            2. J: strain energy density (DG0 space)
            3. dJ_drho : sensitivity of the objective function with respect to the density
                (used for density-based updating strategy)
            4. shape_sensitivity : shape sensitivity in DG0 (used for level-set velocity construction)
        """
        cfg = self.config
        self._update_consist_compliance(rho=rho)
        rho_filtered, rho_proj, drho_p_drho_f = self.filter_density(rho)
        mu, lmbda = effective_lame_params(
            E=self.mat.E, nu=self.mat.nu,
            rho=rho_proj, penalty=self.penalty,
            rho_min=cfg.rho_min,
            rho_max=cfg.rho_max,
        )
        mu_func = fem.Function(self.V0)
        mu_func.x.array[:] = mu
        lmbda_func = fem.Function(self.V0)
        lmbda_func.x.array[:] = lmbda
        u = self.compute_displacement(mu_func, lmbda_func)
        if self.config.write_displacement:
            self._last_displacement = u.copy()

        eps_u = strain(u)
        sgm_u = stress_e(mu=mu_func, lmbda=lmbda_func, epsilon=eps_u)
        sgm_u0 = stress_e(mu=self.mat.mu, lmbda=self.mat.lmbda, epsilon=eps_u)
        v = ufl.TestFunction(self.V0)  # V is the vector in target space

        # compute strain energy density
        J_expr = ufl.inner(sgm_u0, eps_u) * v * ufl.dx
        J_i = fem.assemble_vector(fem.form(
            J_expr
        ))  # u K_0 u, where K_0 is the stiffness matrix without density scaling
        J_cell = J_i.array  # \int u^T K_0 u  dx
        J_avg = J_cell / self.elem_vols  # u^T K_0 u

        rho_penal = cfg.rho_min + (1.0 -cfg.rho_min) * rho_proj ** cfg.penalty
        J_cell_penalized = rho_penal * J_cell

        # compute gradient, and also apply gradient filter
        dJ_drho_b = - self.penalty * (1.0 - cfg.rho_min) * \
                    (rho_proj ** (self.penalty - 1.0)) * J_avg
        dJ_drho_pre = dJ_drho_b * drho_p_drho_f
        dJ_drho_filtered = (
            self.density_filter.apply(dJ_drho_pre, design_mask=self.elem_mask)
            if self.density_filter is not None
            else dJ_drho_pre
        )
        dJ_drho_filtered[~self.elem_mask] = 0.0  # ensure the non-design region has zero sensitivity
        if not return_sens:
            shape_sens = np.zeros_like(rho)  # return 0
        elif cfg.use_approx_shape_sens:
            shape_sens = -J_cell_penalized / self.elem_vols
        else:
            beta_expr =  ufl.inner(sgm_u, eps_u) * v * ufl.dx
            beta_cell = fem.assemble_vector(fem.form(beta_expr)).array
            shape_sens = -beta_cell / self.elem_vols
        
        if self.config.lsm_backend_type == "odelsm":
            shape_sens = -shape_sens # for ODELSM, we use the negative shape sensitivity as velocity

        shape_sens[~self.elem_mask] = 0.0  # ensure the non-design region has zero shape sensitivity
        return DensityLSMOptimTargetResult(
            rho_filtered=rho_filtered,
            J=J_cell_penalized.sum(),
            dJ_drho=dJ_drho_filtered,
            beta=shape_sens,
        )

    def update_level_set(
            self,
            phi: fem.Function,
            beta: fem.Function,
            J: float | None = None,
    ) -> fem.Function:
        """
        Interface for filtering the shape sensitivity field and update boundary
            :math:`phi` based on the velocity field constructed from shape sensitivity.

        Do data transformations and filtering for the level-set update.

        :param phi: the current level-set function, CG1 space
        :param J: the strain energy density, used for the level-set updating strategy.
        :param beta: the sensitivity function
        :return:
        """
        if self.sensitivity_filter is not None:
            self.sensitivity_filter.apply_to_function(beta, design_mask=self.nodal_mask)

        # set the design field of beta (constraint the masked field to be 0)
        beta.x.array[~self.nodal_mask] = 0.0
        beta.x.scatter_forward()
        phi_new = self.levelset_backend.update(
            design_field=phi,
            objective=ObjectiveResult(
                value=J,
                gradient=beta
            )
        )
        return self.filter_level_set(phi_new)

    def filter_level_set(self, phi: fem.Function) -> fem.Function:
        # ========= post-processing of level-set function ===========
        phi_new = self.helmholtz_filter.apply(phi) if self.helmholtz_filter is not None else phi
        if self.allen_chain_filter is not None:
            phi_new = self.allen_chain_filter.apply(phi_new, nodal_mask=self.nodal_mask)
        return phi_new

    def solve(
            self,
            driver_config: DensityLSMDriverConfig | None = None,
            on_epoch: Callable[[int, fem.Function, fem.Function | None, float], None] | None = None,
    ) -> fem.Function:
        """
        Solve the topology optimization problem using the staged density/level-set driver.

        Only create driver instance under step function
        """
        cfg = self.config
        self._prev_interface_area = None
        self._on_epoch = on_epoch
        self.best_result = None
        self._level_set_steps = 0
        result_dir = Path(cfg.result_dir)
        result_dir.mkdir(parents=True, exist_ok=True)
        xdmf_path = result_dir / cfg.result_filename
        if cfg.write_xdmf:
            self._xdmf = io.XDMFFile(self.msh.comm, str(xdmf_path), "w")
            self._xdmf.write_mesh(self.msh)
        else:
            self._xdmf = None

        driver = DensityLSMDriver(
            problem=self,
            phi_init=self.phi,
            config=driver_config
        )

        driver.run()
        if cfg.store_best_result:
            self._post_process_best_result(driver.phi, driver.active_update_type)
        if self._xdmf is not None:
            self._xdmf.close()
            self._xdmf = None
        history_path = Path(cfg.result_dir) / cfg.history_filename
        self.optim_history.save_csv(str(history_path))
        self._on_epoch = None
        self.phi = driver.phi
        return self.phi

    def log_epoch(
            self,
            *,
            method: UpdateStepType,
            phi_fn: fem.Function,
            objective_val: float,
            elapsed: float,
    ) -> None:
        """
        Log per-epoch metrics from the driver.

        Note : using "elapsed" might not be accurate, so we use self.timer instead
        """
        cfg = self.config

        iter_idx = self.scheduler.iteration - 1
        plateau = self.scheduler.last_plateau
        if self.scheduler.stage == SchedulerStage.LEVEL_SET:
            self._level_set_steps += 1
        # note : this add more computation for log, in real implementation but we don't count it in elapsed
        rho_fn, _, _ = self.forward_cast(phi_fn)
        _, rho_proj, _ = self.filter_density(rho_fn.x.array)
        vol_frac = np.mean(rho_fn.x.array[self.elem_mask])  # assume same element volume
        solid_frac = volume_fraction_phi(self.msh, phi_fn, self.elem_mask)

        mnd_val = mnd(rho_fn, rho_min=cfg.rho_min, rho_max=cfg.rho_max)
        gsr_val = gsr(rho_fn, rho_min=cfg.rho_min, rho_max=cfg.rho_max)

        iter_time = elapsed

        if (
            cfg.store_best_result and cfg.use_HJ_steps and method == UpdateStepType.LEVEL_SET
            and self._level_set_steps > cfg.start_best_sample_iter
            and (self.best_result is None or objective_val < self.best_result.J)
            and abs(solid_frac - cfg.vol_frac) <= cfg.best_sample_vf_tol
        ):
            phi_fn.x.scatter_forward()
            self.best_result = DensityLSMBestResult(
                J=float(objective_val),
                phi=phi_fn.x.array.copy(),
                rho=rho_proj.copy(),
                mnd=float(mnd_val),
                solid_frac=float(solid_frac),
                target_vol_frac=float(cfg.vol_frac),
                step_type=method,
                iter_num=iter_idx,
            )

        self.optim_history.add_iteration(
            iter_num=iter_idx,
            strain_energy=objective_val,
            volume_fraction=vol_frac,
            mnd=mnd_val,
            gsr=gsr_val,
            plateau=plateau,
            beta=self.scheduler.get_beta(),
            mean_rc=self.scheduler.last_mean_rc,
            cv=self.scheduler.last_obj_cv,
            delta_t=iter_time,
            solid_frac=solid_frac,
            method=method.value,
            consist_compliance=self._last_consist_compliance,
        )

        self.progress_bar.update()
        self.progress_bar.set_postfix({
            "method": method.value,
            "J": f"{objective_val:.3e}",
            "plateau": plateau,
            "mnd": f"{mnd_val:.3f}",
            "gsr": f"{gsr_val:.3f}",
            "vol": f"{vol_frac:.3f}",
            "beta": f"{self.scheduler.get_beta():.3f}",
            "time": f"{iter_time:.2f}s",
            "solid_frac": f"{solid_frac:.3f}",
        })
        if self._xdmf is not None:
            rho_fn.name = "rho"
            self._xdmf.write_function(rho_fn, iter_idx)
            phi_fn.name = "phi"
            self._xdmf.write_function(phi_fn, iter_idx)
            self._xdmf.write_function(self.mask_func, iter_idx)

            if self.config.write_displacement and self._last_displacement is not None:
                self._last_displacement.name = "displacement"
                self._xdmf.write_function(self._last_displacement, iter_idx)
                
        if self._on_epoch is not None:
            self._on_epoch(iter_idx, phi_fn, rho_fn, objective_val)

    def _post_process_best_result(
            self,
            phi_final: fem.Function,
            step_type: UpdateStepType,
    ) -> None:
        cfg = self.config
        if not cfg.store_best_result:
            return
        phi_reinit = normalize_levelset(phi_final, h_min=self.h_min)
        phi_reinit.x.scatter_forward()
        rho_fn, _, _ = self.forward_cast(phi_reinit)
        _, rho_proj, _ = self.filter_density(rho_fn.x.array)
        objective = self.optim_target(rho_fn.x.array, return_sens=False)
        objective_val = float(objective.J)
        mnd_val = mnd(rho_fn, rho_min=cfg.rho_min, rho_max=cfg.rho_max)
        solid_frac = volume_fraction_phi(self.msh, phi_reinit, self.elem_mask)
        iter_idx = self.scheduler.iteration - 1

        if self.best_result is None or objective_val < self.best_result.J:
            self.best_result = DensityLSMBestResult(
                J=objective_val,
                phi=phi_reinit.x.array.copy(),
                rho=rho_proj.copy(),
                mnd=float(mnd_val),
                solid_frac=solid_frac,
                target_vol_frac=float(cfg.vol_frac),
                step_type=step_type,
                iter_num=iter_idx,
            )

        if self.best_result is None:
            return
        output_path = Path(cfg.result_dir) / cfg.best_result_filename
        comm = self.msh.comm
        if comm.size > 1:
            phi_all = comm.gather(self.best_result.phi, root=0)
            rho_all = comm.gather(self.best_result.rho, root=0)
            if comm.rank != 0:
                return
            best_result = DensityLSMBestResult(
                J=self.best_result.J,
                phi=np.concatenate(phi_all),
                rho=np.concatenate(rho_all),
                mnd=self.best_result.mnd,
                solid_frac=self.best_result.solid_frac,
                target_vol_frac=self.best_result.target_vol_frac,
                step_type=self.best_result.step_type,
                iter_num=self.best_result.iter_num,
            )
        else:
            best_result = self.best_result
        np.save(output_path, best_result, allow_pickle=True)
        if cfg.save_best_result_plot and comm.size == 1:
            plot_path = Path(cfg.result_dir) / cfg.best_result_plot
            title = f"J={best_result.J:.4e}\nsolid={best_result.solid_frac:.3f}"
            save_levelset_contour_2d(
                msh=self.msh,
                phi=best_result.phi,
                title=title,
                output_path=plot_path,
            )

    def _compute_interface_measure(
            self,
            rho: fem.Function,
            threshold: float,
            window: float = 0.05,
    ) -> float:
        """
        Approximate interface measure |Gamma| from a density field using a band around the threshold.

        Elements whose density lies within `window` of `threshold` are counted as
        interface cells; their contribution is scaled by volume^(d-1)/d to estimate
        area/length depending on dimensionality.
        """
        rho_arr = rho.x.array
        mask = np.abs(rho_arr - threshold) <= window
        if not np.any(mask):
            return 0.0
        vols = self.elem_vols[mask]
        dim = self.msh.topology.dim
        area_equiv = np.power(vols, (dim - 1) / dim)
        return float(np.sum(area_equiv))
