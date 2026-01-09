import json 
from typing import List, Dict, Any

class OptimizationHistory:
    """
    Class to track optimization history metrics.
    """
    def __init__(self):
        self.iterations = []
        self.convergence_measures = []
        self.volume_fractions = []
        self.custom_metrics = {}
    
    def add_iteration(self, iter_num: int, convergence: float, vol_frac: float, **custom):
        """Add data from an iteration."""
        self.iterations.append(iter_num)
        self.convergence_measures.append(convergence)
        self.volume_fractions.append(vol_frac)
        
        for key, value in custom.items():
            if key not in self.custom_metrics:
                self.custom_metrics[key] = []
            self.custom_metrics[key].append(value)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert history to dictionary."""
        return {
            'iterations': self.iterations,
            'convergence_measures': self.convergence_measures,
            'volume_fractions': self.volume_fractions,
            **self.custom_metrics
        }
    
    def save_json(self, filepath: str):
        """Save history to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)