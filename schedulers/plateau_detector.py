from collections import deque
from dataclasses import dataclass
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)

def relative_decrease(prev: float, curr: float, eps: float = 1.0e-12) -> float:
    """ relative decrement between two scalar objectives with safe denom."""
    denom = max(abs(prev), eps)
    return (prev - curr) / denom

@dataclass
class PlateauDetectorConfig:
    window: int = 10
    mean_threshold: float = 5.0e-2
    cv_threshold: float = 0.15
    eps: float = 1.0e-12


@dataclass
class PlateauDetectionResult:
    mean_relative_change: Optional[float]
    objective_std: Optional[float]
    objective_cv: Optional[float]
    plateau: bool


class PlateauDetector:
    """Sliding-window plateau detector using mean relative change and target CV."""

    def __init__(self, cfg: PlateauDetectorConfig):
        self.cfg = cfg
        self._objectives: deque[float] = deque(maxlen=cfg.window)
        self._rel_changes: deque[float] = deque(maxlen=cfg.window)
        # Used for logging
        self.mean_rc: Optional[float] = None
        self.objective_cv: Optional[float] = None

    def update(self, objective: float) -> PlateauDetectionResult:
        if np.isnan(objective):  # guard against invalid values
            return PlateauDetectionResult(None, None, None, plateau=False)

        if self._objectives:
            rc = relative_decrease(self._objectives[-1], objective, eps=self.cfg.eps)
            self._rel_changes.append(rc)
        self._objectives.append(objective)

        if len(self._rel_changes) == 0:
            # only 1 element so far, can't compute relative change or CV
            return PlateauDetectionResult(None, None, None, plateau=False)

        # A plateau is small-magnitude objective movement.  The absolute
        # relative change allows mild optimization turbulence in the window.
        mean_rc = float(np.mean(np.abs(self._rel_changes)))
        self.mean_rc = mean_rc

        # Variation is measured on the target, not on relative changes
        obj_arr = np.array(self._objectives)
        obj_std = float(np.std(obj_arr))
        obj_mean = float(np.mean(obj_arr))
        obj_cv = obj_std / max(abs(obj_mean), self.cfg.eps)

        enough_samples = len(self._rel_changes) >= max(3, self.cfg.window // 2)
        plateau = (
            enough_samples
            and mean_rc < self.cfg.mean_threshold
            and obj_cv < self.cfg.cv_threshold
        )
        return PlateauDetectionResult(mean_rc, obj_std, obj_cv, plateau)
