from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Any
from collections import deque

from cellgen.schedulers.plateau_detector import PlateauDetectorConfig, PlateauDetector


class SchedulerStage(Enum):
    DENSITY = "density"
    HEURISTIC = "heuristic"
    LEVEL_SET = "level_set"


class UpdateStepType(Enum):
    DENSITY = "density"
    LEVEL_SET = "level_set"


@dataclass(frozen=True)
class DensityLSMSchedulerConfig:
    """Configuration for DensityLSMScheduler."""
    max_iterations: int = 100
    use_HJ_steps: bool = True  # define whether we use H-J steps, if False, just use density steps with linear beta increase, no stage switch
    density_reinit_interval: int = 10
    level_set_reinit_interval: int = 3
    compare_interval: int = 10   # fixed compare heartbeat for two updating types
    density_iteration_prop: float = 0.30  # stage-1 proportion
    heuristic_prop: float = 0.35          # stage-2 proportion
    plateau_window: int = 10
    plateau_mean_threshold: float = 1e-2  # mean |ΔJ|/|J| threshold
    plateau_cv_threshold: float = 0.15  # coefficient of variation threshold on J
    plateau_eps: float = 1.0e-12  # used for ensure the minimal target value
    min_plateau_interval: int = 5  # min epochs between plateau-driven actions
    # beta scheduling (driver reads these knobs)
    beta_init: float = 10.0
    beta_second: float = 80.0   # an evaluated value for beta after stage 2
    beta_max: float = 500.0
    delta_beta_fast: float = 10.0
    beta_rollback_factor: float = 0.85
    force_switch_threshold: float = 0.90
    cv_shrink_streak: int = 4
    shrink_stagnation_epochs: int = 2
    beta_shrink_factor: float = 0.8
    cv_trend_margin: float = 0.05
    cv_trend_min_level: float = 0.1
    stop_plateau_count: int = 30  # number of successive plateaus to trigger early stopping

    @staticmethod
    def from_problem_config(cfg: Any) -> DensityLSMSchedulerConfig:
        return DensityLSMSchedulerConfig(
            max_iterations=cfg.max_iterations,
            use_HJ_steps=getattr(cfg, "use_HJ_steps", True),
            density_reinit_interval=getattr(cfg, "density_reinit_interval", 10),
            level_set_reinit_interval=getattr(cfg, "level_set_reinit_interval", 3),
            compare_interval=getattr(cfg, "compare_interval", 10),
            density_iteration_prop=getattr(cfg, "density_iteration_prop", 0.30),
            heuristic_prop=getattr(cfg, "heuristic_prop", 0.35),
            plateau_window=getattr(cfg, "plateau_window", 10),
            plateau_mean_threshold=getattr(cfg, "plateau_mean_threshold", 1.0e-2),
            plateau_cv_threshold=getattr(cfg, "plateau_cv_threshold", 0.15),
            plateau_eps=getattr(cfg, "plateau_eps", 1.0e-12),
            min_plateau_interval=getattr(cfg, "min_plateau_interval", 5),
            beta_init=getattr(cfg, "beta_init", 10.0),
            beta_second=getattr(cfg, "beta_second", 80.0),
            beta_max=getattr(cfg, "beta_max", 500.0),
            delta_beta_fast=getattr(cfg, "delta_beta_fast", 10.0),
            beta_rollback_factor=getattr(cfg, "beta_rollback_factor", 0.85),
            force_switch_threshold=getattr(cfg, "force_switch_threshold", 0.90),
            cv_shrink_streak=getattr(cfg, "cv_shrink_streak", 4),
            shrink_stagnation_epochs=getattr(cfg, "shrink_stagnation_epochs", 2),
            beta_shrink_factor=getattr(cfg, "beta_shrink_factor", 0.8),
            cv_trend_margin=getattr(cfg, "cv_trend_margin", 0.05),
            cv_trend_min_level=getattr(cfg, "cv_trend_min_level", 0.1),
            stop_plateau_count=getattr(cfg, "stop_plateau_count", 30),
        )


@dataclass
class SchedulerDecision:
    stage: SchedulerStage
    plateau: bool
    mean_relative_change: Optional[float]
    objective_cv: Optional[float]
    should_reinitialize: bool
    should_compare: bool
    should_stop: bool = False


class DensityLSMScheduler:
    """Three-stage scheduler with plateau detection gating backend switches."""

    def __init__(self, config: DensityLSMSchedulerConfig):
        self.config = config
        self.iteration = 0  # the current iteration number
        self._beta = config.beta_init  # the beta parameter for forward/backward projection

        self._beta_pause_until = -1
        self._density_step_count = 0
        self._level_set_step_count = 0
        self._density_compare_count = 0
        self._level_set_compare_count = 0
        self._prev_stage: SchedulerStage | None = None
        self._prev_step_type: UpdateStepType | None = None
        self._last_density_plateau_iter = -config.min_plateau_interval
        self._last_level_set_plateau_iter = -config.min_plateau_interval
        self._stage1_end = int(config.max_iterations * config.density_iteration_prop)
        self._stage2_end = self._stage1_end + int(config.max_iterations * config.heuristic_prop)

        assert config.cv_shrink_streak % 2 == 0, "cv_shrink_streak should be even to allow symmetric lookback"
        self._cv_queue: deque[float] = deque(maxlen=config.cv_shrink_streak)
        self._cv_half: int = config.cv_shrink_streak // 2
        plateau_cfg = PlateauDetectorConfig(
            window=config.plateau_window,
            mean_threshold=config.plateau_mean_threshold,
            cv_threshold=config.plateau_cv_threshold,
            eps=config.plateau_eps,
        )
        self._plateau_detector = PlateauDetector(plateau_cfg)
        self._last_plateau_action_iter = -config.min_plateau_interval
        self._last_plateau: bool = False
        self.last_mean_rc: Optional[float] = None
        self.last_obj_cv: Optional[float] = None
        self._stage2_beta_increase_speed = (
                (config.beta_second - config.beta_init)/int(config.max_iterations * config.heuristic_prop)
        )
        self._beta_increase_speed_noHJ = (
            (config.beta_second - config.beta_init)/config.max_iterations
        )  # no HJ steps, just linear increase from init to second over all iterations
        self._successive_plateau_count = 0

    def get_beta(self) -> float:
        """
        Return the current beta value.

        This is called in the problem to take the steepness beta
            for cast updating.
        """
        return self._beta

    def pause_beta_for(self, epochs: int) -> None:
        """Pause automatic beta growth for a number of epochs."""
        self._beta_pause_until = max(self._beta_pause_until, self.iteration + max(epochs, 0))

    def shrink_beta(self, factor: float, pause_epochs: int) -> None:
        """Shrink beta by a factor and pause subsequent growth."""
        self._beta = self._beta * factor
        self.pause_beta_for(pause_epochs)

    @property
    def stage(self) -> SchedulerStage:
        if not self.config.use_HJ_steps:
            return SchedulerStage.DENSITY # use the density steps only
        if self.iteration < self._stage1_end:
            return SchedulerStage.DENSITY
        if self.iteration < self._stage2_end:
            return SchedulerStage.HEURISTIC
        return SchedulerStage.LEVEL_SET

    def should_reinitialize(self, density_update: bool) -> bool:
        """Reinitialize based on current update mode and configured interval."""
        interval = (
            self.config.density_reinit_interval
            if density_update
            else self.config.level_set_reinit_interval
        )
        return interval > 0 and self.iteration > 0 and self.iteration % interval == 0

    def _can_take_plateau_action(self, step_type: UpdateStepType) -> bool:
        last_iter = (
            self._last_density_plateau_iter if step_type == UpdateStepType.DENSITY else self._last_level_set_plateau_iter
        )
        return (self.iteration - last_iter) >= self.config.min_plateau_interval

    def step(self, step_type: UpdateStepType, objective: Optional[float] = None) -> SchedulerDecision:
        """
        Advance scheduler one epoch.

        Plateau detection is active only in stages 2 and 3. In stage 2 a plateau
        triggers gradient-comparison request; in stage 3 a plateau while on
        density-based updates triggers an immediate switch to level-set updates.
        """
        stage = self.stage
        stage_changed = stage != self._prev_stage

        if stage_changed:
            self._density_compare_count = 0
            self._level_set_compare_count = 0
            self._density_step_count = 0
            self._level_set_step_count = 0

        # detect method switch and reset per-mode plateau timers
        if self._prev_step_type is None or self._prev_step_type != step_type:
            if step_type == UpdateStepType.DENSITY:
                self._last_density_plateau_iter = self.iteration
            else:
                self._last_level_set_plateau_iter = self.iteration
            self._prev_step_type = step_type
        detection = None
        if objective is not None and stage != SchedulerStage.DENSITY:
            detection = self._plateau_detector.update(objective)

        plateau_flag = False
        mean_rc = None
        obj_cv = None
        should_reinit = False
        should_compare = False
        should_stop = False

        if detection is not None:
            # only output plateau signal if we're past the minimum interval for this step type
            plateau_flag = detection.plateau and self._can_take_plateau_action(step_type)
            mean_rc = detection.mean_relative_change
            if obj_cv is not None:
                obj_cv = detection.objective_cv
                if self._check_oscillate(obj_cv):
                    should_reinit = True
                    self.shrink_beta(
                        factor=self.config.beta_shrink_factor,
                        pause_epochs=self.config.shrink_stagnation_epochs,
                    )
                    # clear half of the cv queue
                    half = len(self._cv_queue) // 2
                    for _ in range(half):
                        self._cv_queue.popleft()

            if plateau_flag:
                self._successive_plateau_count +=1
                if self._successive_plateau_count >= self.config.stop_plateau_count:
                    print(f"Plateau detected for {self._successive_plateau_count} successive checks. Triggering early stopping.")
                    should_reinit = True
                    should_stop = True

                if step_type == UpdateStepType.DENSITY:
                    self._last_density_plateau_iter = self.iteration
                else:
                    self._last_level_set_plateau_iter = self.iteration
            else:
                self._successive_plateau_count = 0  # reset

        # update step counters for reinitialization
        if step_type == UpdateStepType.DENSITY:
            self._density_step_count += 1
            self._level_set_step_count = 0
            self._level_set_compare_count = 0
            if stage == SchedulerStage.HEURISTIC:
                self._density_compare_count += 1
                if 0 < self.config.compare_interval <= self._density_compare_count:
                    should_compare = True
                    self._density_compare_count = 0
            else:
                self._density_compare_count = 0

            if 0 < self.config.density_reinit_interval <= self._density_step_count:
                should_reinit = True
                self._density_step_count = 0
        else:
            self._level_set_step_count += 1
            self._density_step_count = 0
            self._density_compare_count = 0
            if stage == SchedulerStage.HEURISTIC:
                self._level_set_compare_count += 1
                if 0 < self.config.compare_interval <= self._level_set_compare_count:
                    should_compare = True
                    self._level_set_compare_count = 0
            else:
                self._level_set_compare_count = 0

            if 0 < self.config.level_set_reinit_interval <= self._level_set_step_count:
                should_reinit = True
                self._level_set_step_count = 0

        self._update_beta(stage)
        self.iteration += 1
        self._prev_stage = stage

        self._last_plateau = plateau_flag
        self.last_mean_rc = mean_rc
        self.last_obj_cv = obj_cv

        return SchedulerDecision(
            stage=stage,
            plateau=plateau_flag,
            mean_relative_change=mean_rc,
            objective_cv=obj_cv,
            should_reinitialize=should_reinit,
            should_compare=should_compare,
            should_stop=should_stop,
        )

    @property
    def last_plateau(self) -> bool:
        return self._last_plateau

    @property
    def last_mean_relative_change(self) -> Optional[float]:
        return self.last_mean_rc

    @property
    def last_objective_cv(self) -> Optional[float]:
        return self.last_obj_cv

    def _check_oscillate(self, cv: float) -> bool:
        """
        Detect oscillate of the objective,

        Trend criterion (two-sample half-window comparison):
            mean(second half) > (1 + margin) * mean(first half)
            AND mean(second half) > cv_trend_min_level
        :param cv:
        :return:
            whether the result oscillate
        """
        if self.iteration < self._beta_pause_until:
            return False

        self._cv_queue.append(cv)   # append cv to queue
        if len(self._cv_queue) < self._cv_queue.maxlen:
            return False

        vals = list(self._cv_queue)
        first_mean = sum(vals[:self._cv_half]) / self._cv_half
        second_mean = sum(vals[self._cv_half:]) / self._cv_half
        rising = second_mean > (1.0 + self.config.cv_trend_margin) * max(first_mean, 1e-12)
        above_floor = second_mean > self.config.cv_trend_min_level
        return rising and above_floor

    def _update_beta(self, stage: SchedulerStage) -> None:
        """Apply stage-based beta scheduling unless paused."""
        if self._beta_pause_until >= 0 and self.iteration < self._beta_pause_until:
            return

        if not self.config.use_HJ_steps:
            self.beta = min(
                self._beta + self._beta_increase_speed_noHJ,
                self.config.beta_max,
            )
            return

        if stage == SchedulerStage.DENSITY:
            self._beta = self.config.beta_init
        elif stage == SchedulerStage.HEURISTIC:
            self._beta = min(
                self._beta + self._stage2_beta_increase_speed,
                self.config.beta_max,
            )
        elif stage == SchedulerStage.LEVEL_SET:
            self._beta = min(
                self._beta + self.config.delta_beta_fast,
                self.config.beta_max,
            )
