import csv
import json
from typing import Any, Dict, List, Optional

class OptimizationHistory:
    """
    Class to track optimization history metrics.
    """
    def __init__(self):
        self.iterations: List[int] = []
        self.convergence_measures: List[Optional[float]] = []
        self.volume_fractions: List[Optional[float]] = []
        self.strain_energies: List[Optional[float]] = []
        self.vol_frac_changes: List[Optional[float]] = []
        self.mean_nondiscreteness: List[Optional[float]] = []
        self.avg_material_moves: List[Optional[float]] = []
        self.beta_values: List[Optional[float]] = []
        self.custom_metrics: Dict[str, List[Any]] = {}

    def add_iteration(
        self,
        iter_num: int,
        convergence: Optional[float] = None,
        vol_frac: Optional[float] = None,
        *,
        strain_energy: Optional[float] = None,
        mnd: Optional[float] = None,
        avg_material_move: Optional[float] = None,
        beta: Optional[float] = None,
        **custom: Any,
    ) -> None:
        """Add data from an iteration.

        Parameters mirror metrics produced in SIMP / level-set flows so callers
        can push a single structured record per iteration.
        """

        prev_vol = self.volume_fractions[-1] if self.volume_fractions else None
        vol_change = None
        if vol_frac is not None and prev_vol is not None:
            vol_change = vol_frac - prev_vol

        self.iterations.append(iter_num)
        self.convergence_measures.append(convergence)
        self.volume_fractions.append(vol_frac)
        self.strain_energies.append(strain_energy)
        self.vol_frac_changes.append(vol_change)
        self.mean_nondiscreteness.append(mnd)
        self.avg_material_moves.append(avg_material_move)
        self.beta_values.append(beta)

        for key, value in custom.items():
            if key not in self.custom_metrics:
                self.custom_metrics[key] = []
            self.custom_metrics[key].append(value)

    def last(self) -> Dict[str, Any]:
        """Return the most recent record or {} if empty."""
        if not self.iterations:
            return {}

        idx = -1
        record = {
            'iteration': self.iterations[idx],
            'convergence': self.convergence_measures[idx],
            'volume_fraction': self.volume_fractions[idx],
            'strain_energy': self.strain_energies[idx],
            'vol_frac_change': self.vol_frac_changes[idx],
            'mnd': self.mean_nondiscreteness[idx],
            'avg_material_move': self.avg_material_moves[idx],
            'beta': self.beta_values[idx],
        }
        for key, values in self.custom_metrics.items():
            record[key] = values[idx] if values else None
        return record

    def records(self) -> List[Dict[str, Any]]:
        """Return list of per-iteration records for downstream inspection."""
        rows = []
        for i, iter_num in enumerate(self.iterations):
            row = {
                'iteration': iter_num,
                'convergence': self.convergence_measures[i],
                'volume_fraction': self.volume_fractions[i],
                'strain_energy': self.strain_energies[i],
                'vol_frac_change': self.vol_frac_changes[i],
                'mnd': self.mean_nondiscreteness[i],
                'avg_material_move': self.avg_material_moves[i],
                'beta': self.beta_values[i],
            }
            for key, values in self.custom_metrics.items():
                row[key] = values[i] if i < len(values) else None
            rows.append(row)
        return rows

    def to_dict(self) -> Dict[str, Any]:
        """Convert history to dictionary-of-lists for serialization."""
        return {
            'iterations': self.iterations,
            'convergence_measures': self.convergence_measures,
            'volume_fractions': self.volume_fractions,
            'strain_energies': self.strain_energies,
            'vol_frac_changes': self.vol_frac_changes,
            'mean_nondiscreteness': self.mean_nondiscreteness,
            'avg_material_moves': self.avg_material_moves,
            'beta_values': self.beta_values,
            **self.custom_metrics,
        }

    def save_json(self, filepath: str) -> None:
        """Save history to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    def save_csv(self, filepath: str) -> None:
        """Save history to CSV file (one row per iteration)."""
        rows = self.records()
        if not rows:
            # still write headers for base metrics to aid downstream tooling
            rows = []

        base_fields = [
            'iteration',
            'convergence',
            'volume_fraction',
            'strain_energy',
            'vol_frac_change',
            'mnd',
            'avg_material_move',
            'beta',
        ]
        custom_fields = [k for k in self.custom_metrics.keys() if k not in base_fields]
        fieldnames = base_fields + custom_fields

        with open(filepath, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key) for key in fieldnames})
