from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
import numpy as np
from dolfinx import fem, mesh

from cellgen.optim.lsm import compute_velocity_field, update_level_set
from cellgen.backend.optim_backends import LevelSetTypeBackend, ObjectiveResult


@dataclass
class LSMBackendConfig:
    """
    Configuration for the level-set backend.

    The gradient passed in `ObjectiveResult` **must** be the already-filtered
    shape sensitivity :math:`\beta`; the backend does not apply filtering.
    """

    vol_frac: float
    mu_lsm: float = 0.1
    volume_penalty: float = 10.0
    use_hilbertian_extension: bool = True
    velocity_factor: float = 1.0

    @classmethod
    def from_problem_config(cls, cfg: Any) -> LSMBackendConfig:
        return cls(
            vol_frac=cfg.vol_frac,
            mu_lsm=getattr(cfg, "mu_lsm", 0.1),
            volume_penalty=getattr(cfg, "volume_penalty", 10.0),
            use_hilbertian_extension=getattr(cfg, "use_hilbertian_extension", True),
            velocity_factor=getattr(cfg, "velocity_factor", 1.0),
        )


class LSMBackend(LevelSetTypeBackend):
    """Classic level-set backend updating ``phi`` via velocity advection."""

    backend_type: Literal["level_set"] = "level_set"

    def __init__(
        self,
        *,
        cfg: LSMBackendConfig,
        msh: mesh.Mesh,
        V_phi: fem.FunctionSpace,
        V_beta: fem.FunctionSpace,
        h_min: float,
        Delta: float,
        bcs: list[fem.DirichletBC] | None = None,
    ) -> None:
        self.cfg = cfg
        self.msh = msh
        self.V_phi = V_phi
        self.V_beta = V_beta
        self.h_min = h_min
        self.Delta = Delta
        self.bcs = bcs or []
        # this is used for check metrics
        self.last_velocity: fem.Function | None = None

    def update(
        self,
        design_field: fem.Function,
        objective: ObjectiveResult,
        **_: Any,
    ) -> fem.Function:
        """
        Update the level-set field using filtered shape sensitivity ``beta``.

        :param design_field: current level-set field ``phi``.
        :param objective: contains ``objective.objective`` (J) and ``objective.gradient`` as
                          filtered shape sensitivity :math:`\beta`.
        :return: updated ``phi`` after one Hamilton–Jacobi advection step.
        """
        phi = design_field
        beta_val = objective.gradient

        if isinstance(beta_val, fem.Function):
            beta_fn = beta_val
        elif isinstance(beta_val, np.ndarray):
            beta_fn = fem.Function(self.V_beta)
            beta_arr = beta_fn.x.array
            beta_arr[:] = np.asarray(beta_val, dtype=beta_arr.dtype)
            beta_fn.x.array[:] = beta_arr
            beta_fn.x.scatter_forward()
        else:
            raise ValueError("Unsupported type for beta in ObjectiveResult.gradient, use either fem.Function or np.ndarray.")

        V_n = compute_velocity_field(
            phi=phi,
            beta=beta_fn,
            msh=self.msh,
            V_phi=self.V_phi,
            h_min=self.h_min,
            Delta=self.Delta,
            mu_lsm=self.cfg.mu_lsm,
            target_volume=self.cfg.vol_frac,
            volume_penalty=self.cfg.volume_penalty,
            use_hilbertian_extension=self.cfg.use_hilbertian_extension,
            bcs=self.bcs,
        )
        self.last_velocity = V_n
        V_max = float(np.max(np.abs(V_n.x.array)))
        dt = self.h_min / (V_max + 1e-8) * self.cfg.velocity_factor
        phi_new = update_level_set(phi, V_n, dt=dt)
        return phi_new

