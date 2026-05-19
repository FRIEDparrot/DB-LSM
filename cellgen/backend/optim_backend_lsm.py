from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
import numpy as np
import ufl
from dolfinx import fem, mesh

from cellgen.top import compute_velocity_field
from cellgen.backend.optim_backends import LevelSetTypeBackend, ObjectiveResult
from cellgen.utils import element_volumes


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
            velocity_bcs: list[fem.DirichletBC] | None = None,
            elem_mask: np.ndarray | None = None,
            nodal_mask: np.ndarray | None = None, 
    ) -> None:
        self.cfg = cfg
        self.msh = msh
        self.V_phi = V_phi
        self.V_beta = V_beta
        self.h_min = h_min
        self.Delta = Delta
        self.bcs_v = velocity_bcs or []

        assert elem_mask is not None and nodal_mask is not None, "elem_mask and nodal_mask must be provided for LSMBackend."
        self.elem_mask = elem_mask
        self.nodal_mask = nodal_mask

        # this is used for check metrics
        self.last_velocity: fem.Function | None = None
        self.w = 0.0   # leave it zero intentionally 
        self._precompile_levelset_update()

    def _precompile_levelset_update(self):
        self._phi0 = fem.Function(self.V_phi)
        self._Vn = fem.Function(self.V_phi)
        self._g = fem.Function(self.V_phi)
        self._dt = fem.Constant(self.msh, 1.0)  # value updated in-place, no recompile

        nom_grad = ufl.sqrt(
            ufl.inner(ufl.grad(self._phi0), ufl.grad(self._phi0)) + 1e-10
        )
        expr_ufl = self._phi0 + self._dt * (self._Vn * nom_grad + self.w * self._g)
        self._phi_new = fem.Function(self.V_phi)
        self._expr = fem.Expression(
            expr_ufl,
            self.V_phi.element.interpolation_points,
        )

    def _compute_next_level_set(
            self,
            phi0:fem.Function,
            V_n:fem.Function,
            dt,
            g=None):
        self._phi0.x.array[:] = phi0.x.array
        self._Vn.x.array[:] = V_n.x.array
        self._dt.value[...] = dt  # updates Constant in-place, no recompile
        if g is not None:
            self._g.x.array[:] = g.x.array

        self._phi_new.interpolate(self._expr)  # φ₀ + dt·(Vn·|∇φ| + w·g)
        return self._phi_new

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
            raise ValueError(
                "Unsupported type for beta in ObjectiveResult.gradient, use either fem.Function or np.ndarray."
            )
        # zero out the gradient for masked nodes
        # beta_fn.x.array[~self.nodal_mask] = 0.0   # This is controlled by bcs
        beta_fn.x.scatter_forward() 
        V_n = compute_velocity_field(
            phi=phi,
            beta=beta_fn,
            msh=self.msh,
            V_phi=self.V_phi,
            h_min=self.h_min,
            Delta=self.Delta,
            mu_lsm=self.cfg.mu_lsm,
            target_volume=self.cfg.vol_frac,   # this is for considering mask
            volume_penalty=self.cfg.volume_penalty,
            use_hilbertian_extension=self.cfg.use_hilbertian_extension,
            bcs=self.bcs_v,
            elem_mask=self.elem_mask,
        )
        self.last_velocity = V_n
        V_max = float(np.max(np.abs(V_n.x.array)))
        dt = self.h_min / (V_max + 1e-8) * self.cfg.velocity_factor
        phi_new = self._compute_next_level_set(phi, V_n, dt)
        phi_new.x.array[~self.nodal_mask] = phi.x.array[~self.nodal_mask]  # keep masked nodes unchanged
        phi_new.x.scatter_forward()  # ensure consistency across processes
        return phi_new
