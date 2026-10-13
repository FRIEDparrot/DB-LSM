from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from dolfinx import fem, io, mesh

from cellgen.filters import DistanceBasedFilter
from cellgen.homo.cell_homo import CellHomogenization, effective_stiffness_sensitivity
from cellgen.materials import MaterialProperty
from cellgen.utils import Region, element_volumes, min_mesh_size
from cellgen.optim import MMAConfig, MMASolver, solve_optimization_criteria

OptimizationBackend = Literal["oc", "mma"]


@dataclass
class UnitCellOptimProblemConfig:
    """Configuration for density-based unit-cell optimization.

    ``sens_only`` applies a density filter and its exact adjoint gradient.
    ``sens_density`` applies the classical density-weighted sensitivity filter
    to the gradient while leaving the physical density unfiltered. The latter
    is an OC heuristic rather than the derivative of a filtered objective.
    ``volume_tolerance`` is the absolute physical-volume-fraction tolerance
    used by OC bisection; it does not change MMA constraints.
    """

    vol_frac: float
    max_iterations: int = 150
    result_dir: str = "."
    result_filename: str = "unit_cell_density.xdmf"
    density_filename: str = "unit_cell_density.npy"
    filter_type: Literal["sens_density", "sens_only"] = "sens_only"
    penalty: float = 3.5
    filter_p: float = 1.0
    filter_radius: float = 1.2
    rho_min: float = 1e-9
    rho_max: float = 1.0
    move_limit: float = 0.1
    convergence_tolerance: float = 1e-4
    backend: OptimizationBackend = "mma"
    oc_method: Literal["bisection"] = "bisection"
    mma_asyinit: float = 0.5
    mma_asydecr: float = 0.7
    mma_max_subproblem_iter: int = 200
    mma_pdip_tol: float = 1e-3
    mma_auxiliary_penalty: float = 1e5
    mma_auxiliary_penalty_sq: float = 1.0
    mma_log_constraint: bool = False
    volume_tolerance: float = 1e-3
    homogenization_backend: Literal["dolfinx", "warp"] = "dolfinx"
    homogenization_device: str = "cuda:0"
    solver_rtol: float = 1e-8
    solver_maxiter: int = 2000


@dataclass(frozen=True)
class UnitCellObjectiveResult:
    """Objective value, physical-density gradient, and optional diagnostics."""

    value: float
    gradient: np.ndarray
    metrics: dict[str, float] = field(default_factory=dict)


class UnitCellOptimProblem(ABC):
    r"""Base class for density-based periodic unit-cell optimization.

    ``rho0`` is the initial design density. ``design_mask`` marks the entries
    that the optimizer may change; entries outside the mask remain equal to
    their values in ``rho0``. The volume constraint is evaluated using the
    physical density chosen by ``config.filter_type``.

    Subclasses implement :meth:`compute_objective` to select a homogenized
    material target such as Poisson's ratio, bulk modulus, or shear modulus.
    """

    def __init__(
        self,
        mat: MaterialProperty,
        msh: mesh.Mesh,
        rho0: np.ndarray | fem.Function,
        design_mask: np.ndarray,
        config: UnitCellOptimProblemConfig,
        region: Region | None = None,
    ) -> None:
        self.mat = mat
        self.msh = msh
        self.config = config
        if msh.comm.size != 1:
            raise NotImplementedError(
                "UnitCellOptimProblem currently requires a serial mesh; "
                "its density filter and volume constraint are not MPI-distributed."
            )
        self.region = region if region is not None else Region(dim=msh.topology.dim)
        self.V0 = fem.functionspace(msh, ("DG", 0))
        self.elem_vols = element_volumes(msh)
        self.total_volume = float(np.sum(self.elem_vols))

        if not 0.0 < config.vol_frac <= 1.0:
            raise ValueError("vol_frac must be in the interval (0, 1].")
        if config.rho_min < 0.0 or config.rho_min >= config.rho_max:
            raise ValueError("rho_min must be non-negative and less than rho_max.")
        if config.backend not in ("oc", "mma"):
            raise ValueError("Unknown optimization backend; use 'oc' or 'mma'.")

        rho0_array = rho0.x.array if isinstance(rho0, fem.Function) else rho0
        self.rho0 = np.asarray(rho0_array, dtype=float).copy()
        self.design_mask = np.asarray(design_mask, dtype=bool).copy()
        if self.rho0.shape != self.elem_vols.shape:
            raise ValueError("rho0 must contain one value for every local DG0 cell.")
        if self.design_mask.shape != self.rho0.shape:
            raise ValueError("design_mask must have the same shape as rho0.")
        if not np.any(self.design_mask):
            raise ValueError("design_mask must contain at least one design cell.")
        if np.any(self.rho0[self.design_mask] < config.rho_min) or np.any(
            self.rho0[self.design_mask] > config.rho_max
        ):
            raise ValueError("The design entries of rho0 must lie within the density bounds.")

        self.density_filter = DistanceBasedFilter(
            msh,
            rmin=config.filter_radius * min_mesh_size(msh),
            p=self.config.filter_p,
            filter_type="element",
        )
        self.homogenization = CellHomogenization(
            mat=mat,
            msh=msh,
            rho0=self.filter_density(self.rho0),
            region=self.region,
            penalty=config.penalty,
            rho_min=config.rho_min,
            rho_max=config.rho_max,
            backend=config.homogenization_backend,
            device=config.homogenization_device,
            solver_rtol=config.solver_rtol,
            solver_maxiter=config.solver_maxiter,
        )

        self.rho_design = self.rho0.copy()
        self.rho_physical = self.filter_density(self.rho_design)
        self.last_solve_iterations = 0
        self.last_solve_converged = False
        self.last_solve_density_change = float("inf")
        self.solve_history: list[dict[str, float | int]] = []
        self._volume_gradient = self._compute_volume_gradient()
        self._fixed_volume = self._compute_fixed_volume()
        self._validate_volume_target()
        self._mma_solver = self._initialize_mma() if config.backend == "mma" else None

    def filter_density(self, rho: np.ndarray) -> np.ndarray:
        """Return physical density for the selected filter scheme."""

        if self.config.filter_type == "sens_density":
            return np.asarray(rho, dtype=float).copy()
        if self.config.filter_type == "sens_only":
            return self.density_filter.apply(rho, design_mask=self.design_mask)
        raise ValueError(f"Unknown filter_type {self.config.filter_type}.")

    def _filter_gradient(self, rho_design: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        """Apply the exact density-filter adjoint or sensitivity-filter heuristic."""

        physical_gradient = np.asarray(gradient, dtype=float).copy()
        if physical_gradient.shape != self.rho0.shape:
            raise ValueError("The objective gradient must have the same shape as rho0.")
        physical_gradient[~self.design_mask] = 0.0

        if self.config.filter_type == "sens_density":
            # Classical sensitivity filtering is a heuristic: physical density
            # remains unfiltered, while H averages density-weighted sensitivities.
            denominator = np.maximum(rho_design, max(self.config.rho_min, 1e-3))
            design_gradient = self.density_filter.apply(
                rho_design * physical_gradient
            ) / denominator
        elif self.config.filter_type == "sens_only":
            design_gradient = self.density_filter.apply_adjoint(physical_gradient)
        else:
            raise ValueError(f"Unknown filter_type {self.config.filter_type}.")
        design_gradient[~self.design_mask] = 0.0
        return design_gradient

    def _compute_volume_gradient(self) -> np.ndarray:
        """Return the volume derivative for the selected physical-density map."""
        physical_gradient = self.elem_vols.copy()
        physical_gradient[~self.design_mask] = 0.0
        if self.config.filter_type == "sens_density":
            return physical_gradient
        return self.density_filter.apply_adjoint(physical_gradient)

    def _compute_fixed_volume(self) -> float:
        fixed_density = self.rho0.copy()
        fixed_density[self.design_mask] = 0.0
        return float(np.dot(self.filter_density(fixed_density), self.elem_vols))

    def _validate_volume_target(self) -> None:
        cfg = self.config
        weights = self._volume_gradient[self.design_mask]
        target = cfg.vol_frac * self.total_volume
        minimum = self._fixed_volume + cfg.rho_min * float(np.sum(weights))
        maximum = self._fixed_volume + cfg.rho_max * float(np.sum(weights))
        tolerance = 1e-10 * max(self.total_volume, 1.0)
        if target < minimum - tolerance or target > maximum + tolerance:
            raise ValueError(
                "The requested volume fraction is infeasible for rho0, "
                "design_mask, and the configured density bounds."
            )

    def _density_from_design_values(self, values: np.ndarray) -> np.ndarray:
        rho = self.rho0.copy()
        rho[self.design_mask] = values
        return rho

    def _volume_constraint(self, values: np.ndarray) -> tuple[float, np.ndarray]:
        rho_physical = self.filter_density(self._density_from_design_values(values))
        difference = (
            float(np.dot(rho_physical, self.elem_vols)) / self.total_volume
            - self.config.vol_frac
        )
        gradient = self._volume_gradient[self.design_mask] / self.total_volume
        return difference, gradient

    def _lower_volume_constraint(
        self, values: np.ndarray
    ) -> tuple[float, np.ndarray]:
        difference, gradient = self._volume_constraint(values)
        return -difference, -gradient

    def _initialize_mma(self) -> MMASolver:
        cfg = self.config
        active_density = self.rho0[self.design_mask]
        mma = MMASolver(
            low_bnd=np.full_like(active_density, cfg.rho_min),
            up_bnd=np.full_like(active_density, cfg.rho_max),
            config=MMAConfig(
                asyinit=cfg.mma_asyinit,
                asydecr=cfg.mma_asydecr,
                max_subproblem_iter=cfg.mma_max_subproblem_iter,
                pdip_tol=cfg.mma_pdip_tol,
                move=cfg.move_limit,
                auxiliary_penalty=cfg.mma_auxiliary_penalty,
                auxiliary_penalty_sq=cfg.mma_auxiliary_penalty_sq,
                log_constraint=cfg.mma_log_constraint,
            ),
        )
        mma.add_constraint(self._volume_constraint, df_dx=True)
        mma.add_constraint(self._lower_volume_constraint, df_dx=True)
        return mma

    def _update_density(
        self,
        objective: float,
        gradient: np.ndarray,
    ) -> np.ndarray:
        cfg = self.config
        active_density = self.rho_design[self.design_mask]
        active_gradient = gradient[self.design_mask]

        if cfg.backend == "mma":
            if self._mma_solver is None:
                raise RuntimeError("MMA backend was not initialized.")
            # Homogenization objectives can be dimensionless and very small.
            # Normalize them together with their gradient for the MMA solve.
            objective_scale = max(
                float(np.max(np.abs(active_gradient), initial=0.0)),
                1e-12,
            )
            updated = self._mma_solver.step(
                x0=active_density,
                f0=objective / objective_scale,
                df0_dx=active_gradient / objective_scale,
            )
        else:
            if not np.any(active_gradient < 0.0):
                raise ValueError(
                    "OC requires at least one negative sensitivity for its "
                    "multiplicative update; use MMA for this objective."
                )
            active_weights = self._volume_gradient[self.design_mask]
            active_target = cfg.vol_frac * self.total_volume - self._fixed_volume
            active_vol_frac = active_target / float(np.sum(active_weights))
            updated = solve_optimization_criteria(
                rho=active_density,
                dc_drho=active_gradient,
                elem_vols=active_weights,
                vol_frac=active_vol_frac,
                zeta=cfg.move_limit,
                precision=cfg.volume_tolerance,
                rho_min=cfg.rho_min,
                rho_max=cfg.rho_max,
                method=cfg.oc_method,
            )

        rho_new = self.rho0.copy()
        rho_new[self.design_mask] = updated
        return rho_new

    def optim_target(
        self,
        rho_physical: np.ndarray,
        iteration: int,
    ) -> UnitCellObjectiveResult:
        """Compute homogenized stiffness and dispatch the selected objective."""

        stiffness, stiffness_gradient = effective_stiffness_sensitivity(
            self.homogenization,
            rho_physical,
        )
        return self.compute_objective(stiffness, stiffness_gradient, iteration)

    @abstractmethod
    def compute_objective(
        self,
        effective_stiffness: np.ndarray,
        stiffness_gradient: np.ndarray,
        iteration: int,
    ) -> UnitCellObjectiveResult:
        """Return the objective and gradient for one-based ``iteration``."""

        raise NotImplementedError

    def _format_iteration(
        self,
        iteration: int,
        result: UnitCellObjectiveResult,
        change: float,
    ) -> str:
        volume = float(np.dot(self.rho_physical, self.elem_vols)) / self.total_volume
        metrics = " ".join(
            f"{name}={value:.6e}" for name, value in result.metrics.items()
        )
        metrics = f" {metrics}" if metrics else ""
        return (
            f"step={iteration:03d} objective={result.value:.6e}{metrics} "
            f"vol={volume:.6f} change={change:.3e}"
        )

    def solve(self) -> fem.Function:
        """Run the optimization and return the final physical density."""

        cfg = self.config
        result_dir = Path(cfg.result_dir)
        result_dir.mkdir(parents=True, exist_ok=True)
        result_path = result_dir / cfg.result_filename
        density_path = result_dir / cfg.density_filename

        rho_function = fem.Function(self.V0, name="rho")
        rho_function.x.array[:] = self.rho_physical
        rho_function.x.scatter_forward()

        with io.XDMFFile(self.msh.comm, str(result_path), "w") as xdmf:
            xdmf.write_mesh(self.msh)
            xdmf.write_function(rho_function, 0.0)
            for iteration in range(1, cfg.max_iterations + 1):
                result = self.optim_target(self.rho_physical, iteration)
                gradient = self._filter_gradient(self.rho_design, result.gradient)
                rho_new = self._update_density(result.value, gradient)
                change = float(
                    np.max(
                        np.abs(
                            rho_new[self.design_mask]
                            - self.rho_design[self.design_mask]
                        )
                    )
                )
                self.last_solve_iterations = iteration
                self.last_solve_density_change = change
                self.rho_design = rho_new
                self.rho_physical = self.filter_density(rho_new)
                self.solve_history.append({
                    "iteration": iteration,
                    "objective": float(result.value),
                    "density_change": change,
                    "volume_fraction": float(
                        np.dot(self.rho_physical, self.elem_vols) / self.total_volume
                    ),
                })

                rho_function.x.array[:] = self.rho_physical
                rho_function.x.scatter_forward()
                xdmf.write_function(rho_function, float(iteration))
                if self.msh.comm.rank == 0:
                    print(self._format_iteration(iteration, result, change))

                if change < cfg.convergence_tolerance:
                    self.last_solve_converged = True
                    break

        if self.msh.comm.rank == 0:
            np.save(density_path, self.rho_physical)
        return rho_function
