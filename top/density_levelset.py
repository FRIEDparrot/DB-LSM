import time
from pathlib import Path

import ufl
from dolfinx import fem, mesh, io
import numpy as np
from abc import ABC, abstractmethod
from typing import Literal
from dataclasses import dataclass

from cellgen import MaterialProperty
from cellgen.mechanics import stress_e, strain, effective_lame_params
from cellgen.sdf import normalize_levelset
from cellgen.protocols import DensityDisplacementInterface
from cellgen.top.optim_history import OptimizationHistory
from cellgen.top.level_set import compute_velocity_field
from cellgen.filters import (
    DistanceBasedFilter,
    ThresholdProjectionFilter,
    HelmholtzFilter,
    AllenCahnFilter,
)
from cellgen.schedulers import DensityLSMScheduler
from cellgen.optim.optim_backend_oc import OCBackendConfig
from cellgen.protocols.optim_backends import ObjectiveResult
from cellgen.utils import min_mesh_size, element_volumes
from cellgen.top.simp import mnd, gsr

r"""
Topology optimization using Level-set method with density-based updating 
    strategy for better hole searching and faster convergence.

We use the research though similar to the topCut implement
    see https://doi.org/10.1007/s00158-020-02527-1 
"""

DENSITY_LSM_BACKEND_TYPE = Literal["oc", "mma" , "nlspace"]

@dataclass
class DensityLevelSetOptimProblemConfig:
    vol_frac: float = 0.4
    penalty: float = 3.0
    reinit_epoch: int = 10
    backend: DENSITY_LSM_BACKEND_TYPE = "oc"
    rho_min: float = 1e-3
    rho_max: float = 1.0 - 1e-3  # max density, prevent level-set remapping issue
    use_density_filter: bool = True
    use_proj_filter: bool = True
    history_filename: str = "history.csv"
    result_dir: str = "density_lsm_optim_results/"
    result_filename: str ="density_lsm_optim.xdmf"
    # velocity / smoothing controls (mirrored from level-set config)
    apply_sensitivity_filter: bool = True
    sensitivity_filter_radius: float = 2.0
    sensitivity_filter_p: float = 1.25
    apply_helmholtz_filter: bool = False
    helmholtz_filter_alpha: float = 0.1
    helmholtz_apply_times: int = 1
    apply_allen_chain_filter: bool = True
    allen_chain_filter_epsilon_scale: float = 0.6
    allen_chain_filter_mobility: float = 1.0
    allen_chain_filter_dt: float = 0.1
    allen_chain_filter_steps: int = 1
    mu_lsm: float = 0.1
    use_hilbertian_extension: bool = True
    velocity_factor: float = 1.0
    volume_penalty: float = 10.0


class DensityLevelSetOptimProblem(
    ABC,
    DensityDisplacementInterface,
):

    def __init__(self,
                 mat: MaterialProperty,
                 msh: mesh.Mesh,
                 V_phi: fem.FunctionSpace,
                 phi0: fem.Function,
                 config: DensityLevelSetOptimProblemConfig = None):
        """
        Level set optimization with density-based strategy.

        :param msh:
        :param phi0:
        :param config: configures for the problem solver
        """
        if config is None:
            config = DensityLevelSetOptimProblemConfig()

        self.config = config
        self.mat = mat
        self.msh = msh

        self.h_min = min_mesh_size(msh)
        self.phi0 = normalize_levelset(phi0, h_min=self.h_min, factor=5.0)
        # V0 : function space for density, DG0 space
        self.V0 = fem.functionspace(msh, ("DG", 0))
        # V1 : function space for level-set function, typically CG1 space
        self.V1 = V_phi
        self.penalty = config.penalty
        self.density_filter = DistanceBasedFilter(
            msh=msh, rmin=1.5 * self.h_min, p=1.0,
            filter_type="element",
        ) if config.use_density_filter else None
        self.proj_filter = ThresholdProjectionFilter(
            beta=6.0,
            eta=config.vol_frac,
        ) if config.use_proj_filter else None
        self.sensitivity_filter = DistanceBasedFilter(
            msh=msh,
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
        self.Delta = 1.5 * self.h_min
        self.elem_vols = element_volumes(msh=self.msh)
        self.optim_history = OptimizationHistory()
        self._prev_interface_area: float | None = None

        # backend-specific configuration
        self.oc_backend_config = None
        self._objective_callback = None
        if config.backend == "oc":
            def objective_callback(rho_filtered_fn: fem.Function):
                rho_filtered_arr, J_i, dJ_drho, shape_sens = self.optim_target(
                    rho_filtered_fn,
                    is_filtered=True,
                )
                self._last_shape_sensitivity = shape_sens
                return ObjectiveResult(objective=J_i, gradient=dJ_drho)

            self.oc_backend_config = OCBackendConfig.from_problem_config(
                cfg=config,
                beta=self.proj_filter.beta if self.proj_filter else None,
                norm_factor=5.0,
            )
            self._objective_callback = objective_callback

    @abstractmethod
    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        """
        Compute the displacement field based on the current density field
        :return:
        """
        raise NotImplementedError("compute_displacement method must be implemented by subclass")

    def solve(
        self,
        scheduler:DensityLSMScheduler=None,
        max_epoch=100,
    ):
        """
        Solve the topology optimization problem

        :return:
        """
        cfg = self.config
        if cfg.backend == "oc":
            oc_cfg = self.oc_backend_config
            if oc_cfg is None:
                raise ValueError("OC backend config not initialized.")

            backend = oc_cfg.build_backend(
                mat=self.mat,
                V_rho=self.V0,
                V_phi=self.V1,
                h_min=self.h_min,
                elem_vols=self.elem_vols,
                objective_callback=self._objective_callback,
            )

            phi = self.phi0
            rho_cast = backend.forward_cast(phi)
            rho = rho_cast.field

            result_dir = Path(cfg.result_dir)
            result_dir.mkdir(parents=True, exist_ok=True)
            xdmf_path = result_dir / cfg.result_filename
            xdmf = io.XDMFFile(self.msh.comm, str(xdmf_path), "w")
            xdmf.write_mesh(self.msh)
            for epoch in range(max_epoch):
                t0 = time.time()
                rho_filtered_arr, J_i, dJ_drho, shape_sens = self.optim_target(rho)
                rho_filtered_fn = fem.Function(self.V0)
                rho_filtered_fn.x.array[:] = rho_filtered_arr
                rho_filtered_fn.x.scatter_forward()

                objective = ObjectiveResult(objective=J_i, gradient=dJ_drho)
                rho, objective = backend.update(
                    rho_filtered=rho_filtered_fn,
                    design_field=rho,
                    objective=objective,
                )

                if (epoch + 1) % cfg.reinit_epoch == 0:
                    phi_new = backend.backward_cast(rho)
                    phi.x.array[:] = phi_new.x.array[:]
                    phi.x.scatter_forward()

                interface_area = self._compute_interface_measure(rho, threshold=cfg.vol_frac)
                tai = (
                    (interface_area - self._prev_interface_area) / self._prev_interface_area
                    if self._prev_interface_area is not None and self._prev_interface_area != 0.0
                    else None
                )
                self._prev_interface_area = interface_area

                mnd_val = mnd(rho, rho_min=cfg.rho_min, rho_max=cfg.rho_max)
                gsr_val = gsr(rho, rho_min=cfg.rho_min, rho_max=cfg.rho_max)
                avg_grad = float(np.mean(objective.gradient)) if objective.gradient is not None else None
                strain_energy = float(np.sum(objective.objective)) if objective.objective is not None else None

                self.optim_history.add_iteration(
                    iter_num=epoch,
                    strain_energy=strain_energy,
                    mnd=mnd_val,
                    target_gradient=avg_grad,
                    gsr=gsr_val,
                    interface_area=interface_area,
                    tai=tai,
                )

                print(
                    "epoch: {},  J: {:.4f} time: {:.2f}s, area: {:.3f}, tai: {}, mnd: {:.3f}, gsr: {:.3f}".format(
                        epoch,
                        strain_energy if strain_energy is not None else 0.0,
                        time.time() - t0,
                        interface_area,
                        f"{tai:.3f}" if tai is not None else "n/a",
                        mnd_val,
                        gsr_val,
                    )
                )
                xdmf.write_function(rho, epoch)
            xdmf.close()
            history_path = Path(cfg.result_dir) / cfg.history_filename
            self.optim_history.save_csv(str(history_path))
            return phi
        else:
            raise NotImplementedError(f"Backend {cfg.backend} not implemented yet")

    def optim_target(
        self,
        rho: fem.Function,
    ):
        r"""
        Global sensitivity analysis on whole phi domain,
            making faster iteration and better hole generation.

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
        rho_arr = rho.x.array
        rho_filtered = (
            self.density_filter.apply(rho_arr)
            if self.density_filter is not None
            else rho_arr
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
        v = ufl.TestFunction(self.V0)   # V is the vector in target space

        # compute strain energy density
        J_expr = ufl.inner(sgm_u, eps_u) * v * ufl.dx
        J_i = fem.assemble_vector(fem.form(
            J_expr
        ))  # Energy density at each element
        J_cell = J_i.array
        J_avg = J_cell / self.elem_vols

        # compute gradient, and also apply gradient filter
        dJ_drho_b = - self.penalty * (1.0 - cfg.rho_min) * \
            (rho_p ** (self.penalty - 1.0)) * J_avg / self.mat.E
        dJ_drho_pre = dJ_drho_b * drho_p_drho_f
        dJ_drho = (
            self.density_filter.apply(dJ_drho_pre)
            if self.density_filter is not None
            else dJ_drho_pre
        )
        shape_sensitivity = -J_avg
        return rho_filtered, J_avg, dJ_drho, shape_sensitivity

    def compute_velocity_from_shape(
        self,
        phi: fem.Function,
        shape_sensitivity: np.ndarray,
    ) -> fem.Function:
        """
        Build V_n from a shape sensitivity field using the shared velocity helper.

        This do an weighted L2 projection where beta is in DG0 space.
            But it's often enough to solve the velocity field.
        """
        beta_arr = shape_sensitivity
        if self.sensitivity_filter is not None:
            beta_arr = self.sensitivity_filter.apply(shape_sensitivity)

        beta_fn = fem.Function(self.V0)
        beta_fn.x.array[:] = beta_arr
        beta_fn.x.scatter_forward()

        V_n = compute_velocity_field(
            phi=phi,
            beta=beta_fn,
            msh=self.msh,
            V_phi=self.V1,
            h_min=self.h_min,
            Delta=self.Delta,
            mu_lsm=self.config.mu_lsm,
            target_volume=self.config.vol_frac,
            volume_penalty=self.config.volume_penalty,
            use_hilbertian_extension=self.config.use_hilbertian_extension,
            bcs=[],
        )
        return V_n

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

