from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Any

from cellgen.schedulers.plateau_detector import PlateauDetectorConfig, PlateauDetector

class SchedulerStage(Enum):
    DENSITY = "density"
    HEURISTIC = "heuristic"
    LEVEL_SET = "level_set"

@dataclass
class DensityLSMSchedulerConfig:
    """Configuration for DensityLSMScheduler."""
    max_iterations: int = 100
    density_reinit_interval: int = 10
    level_set_reinit_interval: int = 3
    density_iteration_prop: float = 0.30      # stage-1 proportion
    heuristic_prop: float = 0.40              # stage-2 proportion
    plateau_window: int = 10
    plateau_mean_threshold: float = 5.0e-3    # mean |ΔJ|/|J| threshold
    plateau_cv_threshold: float = 0.10        # coefficient of variation threshold on J
    plateau_eps: float = 1.0e-12              # used for ensure the minimal target value
    min_plateau_interval: int = 5             # min epochs between plateau-driven actions
    # beta scheduling (driver reads these knobs)
    beta_init: float = 8.0
    beta_max: float = 80.0
    delta_beta_slow: float = 0.35
    delta_beta_fast: float = 2.0
    beta_rollback_factor: float = 0.85

    @staticmethod
    def from_problem_config(cfg: Any) -> DensityLSMSchedulerConfig:
        return DensityLSMSchedulerConfig(
            max_iterations=cfg.max_iterations,
            density_reinit_interval=getattr(cfg, "density_reinit_interval", 5),
            level_set_reinit_interval=getattr(cfg, "level_set_reinit_interval", 3),
            density_iteration_prop=getattr(cfg, "density_iteration_prop", 0.30),
            heuristic_prop=getattr(cfg, "heuristic_prop", 0.40),
            plateau_window=getattr(cfg, "plateau_window", 10),
            plateau_mean_threshold=getattr(cfg, "plateau_mean_threshold", 5.0e-3),
            plateau_cv_threshold=getattr(cfg, "plateau_cv_threshold", 0.10),
            plateau_eps=getattr(cfg, "plateau_eps", 1.0e-12),
            min_plateau_interval=getattr(cfg, "min_plateau_interval", 5),
            beta_init=getattr(cfg, "beta_init", 8.0),
            beta_max=getattr(cfg, "beta_max", 80.0),
            delta_beta_slow=getattr(cfg, "delta_beta_slow", 0.35),
            delta_beta_fast=getattr(cfg, "delta_beta_fast", 2.0),
            beta_rollback_factor=getattr(cfg, "beta_rollback_factor", 0.85),
        )

@dataclass
class SchedulerDecision:
    stage: SchedulerStage
    density_update: bool
    plateau: bool
    mean_relative_change: Optional[float]
    objective_cv: Optional[float]
    should_compare_gradients: bool
    should_switch_to_level_set: bool


class DensityLSMScheduler:
    """Three-stage scheduler with plateau detection gating backend switches."""

    def __init__(self, config: DensityLSMSchedulerConfig):
        self.config = config
        self.iteration = 0
        self.beta = config.beta_init   # the beta parameter for forward/backward projection
        self._density_update = True
        self._beta_pause_until = -1
        self._stage1_end = int(config.max_iterations * config.density_iteration_prop)
        self._stage2_end = self._stage1_end + int(config.max_iterations * config.heuristic_prop)
        plateau_cfg = PlateauDetectorConfig(
            window=config.plateau_window,
            mean_threshold=config.plateau_mean_threshold,
            cv_threshold=config.plateau_cv_threshold,
            eps=config.plateau_eps,
        )
        self._plateau_detector = PlateauDetector(plateau_cfg)
        self._last_plateau_action_iter = -config.min_plateau_interval

    def set_beta(self, beta: float) -> None:
        """Set beta parameter with optional clamping to configured max."""
        self.beta = min(beta, self.config.beta_max)

    def pause_beta_for(self, epochs: int) -> None:
        """Pause automatic beta growth for a number of epochs."""
        self._beta_pause_until = max(self._beta_pause_until, self.iteration + max(epochs, 0))

    @property
    def stage(self) -> SchedulerStage:
        if self.iteration < self._stage1_end:
            return SchedulerStage.DENSITY
        if self.iteration < self._stage2_end:
            return SchedulerStage.HEURISTIC
        return SchedulerStage.LEVEL_SET

    @property
    def density_update(self) -> bool:
        return self._density_update

    @property
    def level_set_update(self) -> bool:
        return not self._density_update

    def should_reinitialize(self) -> bool:
        """Reinitialize based on current update mode and configured interval."""
        interval = (
            self.config.density_reinit_interval
            if self._density_update
            else self.config.level_set_reinit_interval
        )
        return interval > 0 and self.iteration > 0 and self.iteration % interval == 0

    def _can_take_plateau_action(self) -> bool:
        return (self.iteration - self._last_plateau_action_iter) >= self.config.min_plateau_interval

    def step(self, objective: Optional[float] = None) -> SchedulerDecision:
        """
        Advance scheduler one epoch.

        Plateau detection is active only in stages 2 and 3. In stage 2 a plateau
        triggers gradient-comparison request; in stage 3 a plateau while on
        density-based updates triggers an immediate switch to level-set updates.
        """
        stage = self.stage
        detection = None
        if objective is not None and stage != SchedulerStage.DENSITY:
            detection = self._plateau_detector.update(objective)

        should_compare = False
        should_switch = False
        plateau_flag = False
        mean_rc = None
        obj_cv = None

        if detection is not None:
            plateau_flag = detection.plateau
            mean_rc = detection.mean_relative_change
            obj_cv = detection.objective_cv

            if plateau_flag and self._can_take_plateau_action():
                if stage == SchedulerStage.HEURISTIC:
                    should_compare = True  # caller should compute both gradients
                    self._last_plateau_action_iter = self.iteration
                elif stage == SchedulerStage.LEVEL_SET and self._density_update:
                    should_switch = True   # should switch to level-set method immediately
                    self._density_update = False
                    self._last_plateau_action_iter = self.iteration

        self._update_beta(stage)
        self.iteration += 1

        return SchedulerDecision(
            stage=stage,
            density_update=self._density_update,
            plateau=plateau_flag,
            mean_relative_change=mean_rc,
            objective_cv=obj_cv,
            should_compare_gradients=should_compare,
            should_switch_to_level_set=should_switch,
        )

    def _update_beta(self, stage: SchedulerStage) -> None:
        """Apply stage-based beta scheduling unless paused."""
        if self._beta_pause_until >= 0 and self.iteration < self._beta_pause_until:
            return

        if stage == SchedulerStage.DENSITY:
            self.beta = self.config.beta_init
        elif stage == SchedulerStage.HEURISTIC:
            self.beta = min(
                self.beta + self.config.delta_beta_slow,
                self.config.beta_max,
            )
        elif stage == SchedulerStage.LEVEL_SET:
            if self._density_update:
                self.beta = min(
                    self.beta + self.config.delta_beta_fast,
                    self.config.beta_max,
                )

