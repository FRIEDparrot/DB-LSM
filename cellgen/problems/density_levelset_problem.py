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

from cellgen.backend import (
    OCBackendConfig, OCBackend,
    DensityTypeBackend,
    MMABridgedBackend,
    LevelSetTypeBackend, LSMBackendConfig, LSMBackend,
    ObjectiveResult, MMADensityBackend, DensityBridgedTypeBackend
)

from cellgen.drivers import DensityLSMDriver, DensityLSMDriverConfig
from cellgen.interfaces import (
    DensityDisplacementInterface,
    DensityLSMProblemProtocol,
    DensityLSMOptimTargetResult,
)
from cellgen.interfaces import ForwardCastResult
from cellgen.optim import OptimizationHistory
from cellgen.top.lsm_density import (
    level_set_to_density,
)
from cellgen.filters import (
    DistanceBasedFilter,
    ThresholdProjectionFilter,
    HelmholtzFilter,
    AllenCahnFilter,
)

from cellgen.utils import min_mesh_size, element_volumes, nodal_volumes
from cellgen.metrics import gsr, mnd
from cellgen.schedulers.density_lsm_scheduler import (
    DensityLSMScheduler,
    DensityLSMSchedulerConfig,
    UpdateStepType,
)

r"""
Topology optimization using Level-set method with density-based updating 
    strategy for better hole searching and faster convergence.

We use the research though similar to the topCut implement

    .. seealso::
    
      https://doi.org/10.1007/s00158-020-02527-1 
"""

DENSITY_LSM_BACKEND_TYPE = Literal["oc", "mma", "mma-bridged"]


@dataclass
class DensityLevelSetOptimProblemConfig:
    """
    Configuration for the density-level-set optimization problem.
    """
    vol_frac: float  # this must be set by user, as it controls the volume constraint
    history_filename: str = "history.csv"
    result_dir: str = "density_lsm_optim_results/"
    result_filename: str = "density_lsm_optim.xdmf"
    norm_factor: float = 5.0  # factor to control the normalization of level-set function

    # ====================== filter settings  ======================
    apply_density_filter: bool = True
    apply_proj_filter: bool = True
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
    density_reinit_interval: int = 5
    level_set_reinit_interval: int = 5
    density_iteration_prop: float = 0.30  # stage-1 proportion
    heuristic_prop: float = 0.40  # stage-2 proportion
    plateau_window: int = 10
    plateau_mean_threshold: float = 5.0e-3  # mean |ΔJ|/|J| threshold
    plateau_cv_threshold: float = 0.10  # coefficient of variation threshold on J
    plateau_eps: float = 1.0e-12  # used for ensure the minimal target value
    min_plateau_interval: int = 5  # min epochs between plateau-driven actions
    # beta scheduling (driver reads these knobs)
    beta_init: float = 8.0
    beta_second: float = 100.0
    beta_max: float = 100.0
    beta_rollback_factor: float = 0.85
    force_switch_threshold: float = 0.90
    cv_shrink_streak: int = 4

    # =========== Density optimization backend configuration, for backend configs ============
    # .. seealso::
    #     Module cellgen.optim.optim_backend_oc.OCBackendConfig
    # ========================================================================================

    penalty: float = 3.0
    backend_type: DENSITY_LSM_BACKEND_TYPE = "oc"
    rho_min: float = 1e-3
    rho_max: float = 1.0 - 1e-3  # max density, prevent level-set remapping issue

    # velocity / smoothing controls (mirrored from level-set config)
    mu_lsm: float = 0.1
    use_hilbertian_extension: bool = True
    velocity_factor: float = 1.0
    volume_penalty: float = 10.0


class DensityLSMOptimProblem(
    ABC,
    DensityDisplacementInterface,
    DensityLSMProblemProtocol
):
    def __init__(self,
                 mat: MaterialProperty,
                 msh: mesh.Mesh,
                 V0: fem.FunctionSpace,
                 V1: fem.FunctionSpace,
                 phi0: fem.Function,
                 config: DensityLevelSetOptimProblemConfig = None):
        """
        Level set optimization with density-based strategy.

        :param msh:
        :param phi0:
        :param V0: function space for density, DG0 space
        :param V1: function space for level-set function, typically CG1 space
        :param config: configures for the problem solver
        """
        if config is None:
            config = DensityLevelSetOptimProblemConfig()

        self.config: DensityLevelSetOptimProblemConfig = config
        self.mat = mat
        self.msh = msh
        self.V0 = V0
        self.V1 = V1
        self.h_min = min_mesh_size(msh)
        self.phi0 = normalize_levelset(phi0, h_min=self.h_min, factor=5.0)
        self.phi = self.phi0.copy()  # copy an exact function

        self.penalty = config.penalty
        self.density_filter = DistanceBasedFilter(
            msh=msh, rmin=1.5 * self.h_min, p=1.0,
            filter_type="element",
        ) if config.apply_density_filter else None
        self._initialize_filters()
        self.Delta = 1.5 * self.h_min
        self.elem_vols = element_volumes(msh=self.msh)
        self.nodal_vols = nodal_volumes(msh=self.msh)
        self.optim_history = OptimizationHistory()
        self._prev_interface_area: float | None = None
        self._on_epoch = None

        # backend-specific configuration
        self.oc_backend_config: OCBackendConfig | None = None

        self.density_backend: DensityTypeBackend | None = None
        self.density_bridged_backend: DensityBridgedTypeBackend | None = None
        self._build_density_backend()
        self.levelset_backend: LevelSetTypeBackend = self._build_levelset_backend()

        self.scheduler: DensityLSMScheduler = self._build_scheduler()
        self._xdmf: io.XDMFFile | None = None

    @abstractmethod
    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        """
        Compute the displacement field based on the current density field
        :return:
        """
        raise NotImplementedError("compute_displacement method must be implemented by subclass")

    def _initialize_filters(self):
        config = self.config
        self.proj_filter = ThresholdProjectionFilter(
            beta=6.0,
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

    def _build_density_backend(self) -> None:
        cfg = self.config
        if cfg.backend_type == "oc":
            oc_cfg = OCBackendConfig.from_problem_config(cfg)
            if oc_cfg is None:
                raise ValueError("OC backend config not initialized.")
            self.density_backend=OCBackend(
                cfg=oc_cfg,
                elem_vols=self.elem_vols,
            )
        elif cfg.backend_type == "mma":
            self.density_backend = MMADensityBackend(
                elem_vols=self.elem_vols,
                vf=cfg.vol_frac,
            )
        elif cfg.backend_type == "mma-bridged":
            self.density_bridged_backend = MMABridgedBackend(
                nodal_vols=self.nodal_vols,
                vf=cfg.vol_frac,
                rho_min=cfg.rho_min,
                rho_max=cfg.rho_max,
            )
        else:
            raise NotImplementedError(f"Backend {cfg.backend_type} not implemented yet")

    def _build_levelset_backend(self) -> LevelSetTypeBackend:
        cfg = self.config
        lsm_backend_config: LSMBackendConfig = LSMBackendConfig.from_problem_config(cfg)
        return LSMBackend(
            cfg=lsm_backend_config,
            msh=self.msh,
            V_phi=self.V1,
            V_beta=self.V0,
            h_min=self.h_min,
            Delta=self.Delta,
            bcs=[],
        )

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
        return level_set_to_density(
            phi,
            V_rho=self.V0,
            vol_frac=cfg.vol_frac,
            beta=self.scheduler.get_beta(),
        )

    def optim_target(
            self,
            rho: np.ndarray,
    ) -> DensityLSMOptimTargetResult:
        r"""
        Compute the objective in density domain

        objective:

        .. math::
            \min_{\phi} C (\rho (\phi), u(\rho(\phi))) = \int_{\Omega} \sigma(\overline{\rho}, u(\overline{\rho})) : \epsilon (u(\overline{\rho})) d\Omega

        strain energy density :

        .. math::
            \begin{aligned}
            &  c = \int_{\Omega} \sigma : \epsilon d\Omega = \int_{\Omega} J d\Omega \\
            &  J = u^{T} K_{0, u} u = \sigma : \epsilon \\
            & \frac{ \partial c(\rho) }{ \partial \rho_{i} } = -  u^{T} \frac{ \partial K }{ \partial u } u  = -  p \rho_{i}^{p-1} J
            \end{aligned}
        :param rho: density function in the design domain, typically in DG0 space
        :return:
            1. rho_filtered : filtered density
            2. J: strain energy density (DG0 space)
            3. dJ_drho : sensitivity of the objective function with respect to the density
                (used for density-based updating strategy)
            4. shape_sensitivity : shape sensitivity in DG0 (used for level-set velocity construction)
        """
        cfg = self.config
        rho_filtered = (
            self.density_filter.apply(rho)
            if self.density_filter is not None
            else rho
        )
        if self.proj_filter is not None:
            rho_p, drho_p_drho_f = self.proj_filter.apply(rho_filtered)
        else:
            rho_p = rho_filtered
            drho_p_drho_f = np.ones_like(rho_p)
        mu, lmbda = effective_lame_params(
            E=self.mat.E, nu=self.mat.nu,
            rho=rho_p, penalty=self.penalty,
            rho_min=cfg.rho_min,
            rho_max=cfg.rho_max,
        )
        mu_func = fem.Function(self.V0)
        mu_func.x.array[:] = mu
        lmbda_func = fem.Function(self.V0)
        lmbda_func.x.array[:] = lmbda
        u = self.compute_displacement(mu_func, lmbda_func)

        eps_u = strain(u)
        sgm_u = stress_e(mu_func, lmbda_func, eps_u)
        v = ufl.TestFunction(self.V0)  # V is the vector in target space

        # compute strain energy density
        J_expr = ufl.inner(sgm_u, eps_u) * v * ufl.dx
        J_i = fem.assemble_vector(fem.form(
            J_expr
        ))  # Energy density at each element
        J_cell = J_i.array
        J_avg = J_cell / self.elem_vols

        # compute gradient, and also apply gradient filter
        dJ_drho_b = - self.penalty * (1.0 - cfg.rho_min) * \
                    (rho_p ** (self.penalty - 1.0)) * J_avg
        dJ_drho_pre = dJ_drho_b * drho_p_drho_f
        dJ_drho_filtered = (
            self.density_filter.apply(dJ_drho_pre)
            if self.density_filter is not None
            else dJ_drho_pre
        )
        shape_sensitivity = -J_avg
        return DensityLSMOptimTargetResult(
            rho_filtered=rho_filtered,
            J=J_cell.sum(),
            dJ_drho=dJ_drho_filtered,
            beta=shape_sensitivity,
        )

    # def update_density(
    #         self,
    #         rho: np.ndarray,
    #         dJ_drho: np.ndarray,
    #         J: float | None = None,
    # ) -> np.ndarray:
    #     """
    #     Density Update interface for the density field, do density update
    #
    #     Here rho is filtered density, and dJ_drho is the sensitivity of the objective function with respect to the density,
    #         also filtered and projected to DG0 space.
    #     :param rho:
    #     :param J: strain energy density, used for the density-based updating strategy.
    #         Note that this is not the global objective value, but the local energy density at each element.
    #     :param dJ_drho:
    #     :return:
    #     """
    #     objective = ObjectiveResult(
    #         value=J,
    #         gradient=dJ_drho,
    #     )
    #     rho_new = self.density_backend.update(
    #         design_field=rho,
    #         objective=objective,
    #     )
    #     return rho_new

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
            self.sensitivity_filter.apply_to_function(beta)
        phi_new = self.levelset_backend.update(
            design_field=phi,
            objective=ObjectiveResult(
                value=J,
                gradient=beta
            )
        )
        if self.helmholtz_filter is not None:
            phi_new = self.helmholtz_filter.apply(phi_new)
        if self.allen_chain_filter is not None:
            phi_new = self.allen_chain_filter.apply(phi_new)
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
        result_dir = Path(cfg.result_dir)
        result_dir.mkdir(parents=True, exist_ok=True)
        xdmf_path = result_dir / cfg.result_filename
        self._xdmf = io.XDMFFile(self.msh.comm, str(xdmf_path), "w")
        self._xdmf.write_mesh(self.msh)

        driver = DensityLSMDriver(
            problem=self,
            phi_init=self.phi,
            config=driver_config
        )

        driver.run()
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
        """
        cfg = self.config

        iter_idx = self.scheduler.iteration - 1
        plateau = self.scheduler.last_plateau
        rho_fn, _, _ = self.forward_cast(phi_fn)
        vol_frac = np.mean(rho_fn.x.array)
        mnd_val = mnd(rho_fn, rho_min=cfg.rho_min, rho_max=cfg.rho_max)
        gsr_val = gsr(rho_fn, rho_min=cfg.rho_min, rho_max=cfg.rho_max)

        self.optim_history.add_iteration(
            iter_num=iter_idx,
            strain_energy=objective_val,
            volume_fraction=vol_frac,
            mnd=mnd_val,
            gsr=gsr_val,
            plateau=plateau,
            beta=self.scheduler.get_beta(),
            mean_rc=self.scheduler.last_mean_rc,
            cv=self.scheduler.last_obj_cv
        )
        print(
            "epoch: {}, method: {}, plateau: {}, J: {:.4f} time: {:.2f}s, mnd: {:.3f}, gsr: {:.3f}, vol: {:.3f}, beta:{:.3f}".format(
                iter_idx,
                method.value,
                plateau,
                objective_val if objective_val is not None else 0.0,
                elapsed,
                mnd_val,
                gsr_val,
                vol_frac,
                self.scheduler.get_beta()
            )
        )

        if self._xdmf is not None:
            rho_fn.name = "rho"
            self._xdmf.write_function(rho_fn, iter_idx)
            phi_fn.name = "phi"
            self._xdmf.write_function(phi_fn, iter_idx)

        if self._on_epoch is not None:
            self._on_epoch(iter_idx, phi_fn, rho_fn, objective_val)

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
