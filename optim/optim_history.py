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
        self.mean_non_discreteness: List[Optional[float]] = []
        self.avg_material_moves: List[Optional[float]] = []
        self.beta_values: List[Optional[float]] = []
        self.target_gradients: List[Optional[float]] = []
        self.gray_scale_ratios: List[Optional[float]] = []
        self.interface_areas: List[Optional[float]] = []
        self.topo_activity_index: List[Optional[float]] = []
        self.custom_metrics: Dict[str, List[Any]] = {}

    def clear(self) -> None:
        """Clear all recorded history and custom metrics."""
        self.iterations.clear()
        self.convergence_measures.clear()
        self.volume_fractions.clear()
        self.strain_energies.clear()
        self.vol_frac_changes.clear()
        self.mean_non_discreteness.clear()
        self.avg_material_moves.clear()
        self.beta_values.clear()
        self.target_gradients.clear()
        self.gray_scale_ratios.clear()
        self.interface_areas.clear()
        self.topo_activity_index.clear()
        self.custom_metrics = {}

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
        target_gradient: Optional[float] = None,
        gsr: Optional[float] = None,
        interface_area: Optional[float] = None,
        tai: Optional[float] = None,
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
        self.mean_non_discreteness.append(mnd)
        self.avg_material_moves.append(avg_material_move)
        self.beta_values.append(beta)
        self.target_gradients.append(target_gradient)
        self.gray_scale_ratios.append(gsr)
        self.interface_areas.append(interface_area)
        self.topo_activity_index.append(tai)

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
            'volume_fraction_phi': self.volume_fractions[idx],
            'strain_energy': self.strain_energies[idx],
            'vol_frac_change': self.vol_frac_changes[idx],
            'mnd': self.mean_non_discreteness[idx],
            'avg_material_move': self.avg_material_moves[idx],
            'beta': self.beta_values[idx],
            'target_gradient': self.target_gradients[idx],
            'gsr': self.gray_scale_ratios[idx],
            'interface_area': self.interface_areas[idx],
            'tai': self.topo_activity_index[idx],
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
                'volume_fraction_phi': self.volume_fractions[i],
                'strain_energy': self.strain_energies[i],
                'vol_frac_change': self.vol_frac_changes[i],
                'mnd': self.mean_non_discreteness[i],
                'avg_material_move': self.avg_material_moves[i],
                'beta': self.beta_values[i],
                'target_gradient': self.target_gradients[i],
                'gsr': self.gray_scale_ratios[i],
                'interface_area': self.interface_areas[i],
                'tai': self.topo_activity_index[i],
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
            'mean_non_discreteness': self.mean_non_discreteness,
            'avg_material_moves': self.avg_material_moves,
            'beta_values': self.beta_values,
            'target_gradients': self.target_gradients,
            'gray_scale_ratios': self.gray_scale_ratios,
            'interface_areas': self.interface_areas,
            'topo_activity_index': self.topo_activity_index,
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
            'volume_fraction_phi',
            'strain_energy',
            'vol_frac_change',
            'mnd',
            'avg_material_move',
            'beta',
            'target_gradient',
            'gsr',
            'interface_area',
            'tai',
        ]
        custom_fields = [k for k in self.custom_metrics.keys() if k not in base_fields]
        fieldnames = base_fields + custom_fields
        try:
            with open(filepath, 'w', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                for row in rows:
                    writer.writerow({key: row.get(key) for key in fieldnames})
        except Exception as e:
            print(f"Failed to save optimization history to {filepath}: {e}")