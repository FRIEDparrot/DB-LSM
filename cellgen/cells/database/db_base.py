from __future__ import annotations

import pickle
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Optional, TypeVar, Generic

# Define type variables for generics
TRecord = TypeVar('TRecord')
TCell = TypeVar('TCell')

# ---------------------------------------------------------------------------
# Base Database Class
# ---------------------------------------------------------------------------

class CellDatabase(ABC, Generic[TRecord, TCell]):
    """Abstract base class for in-memory databases of lattice cell records."""
    
    def __init__(self, records: List[TRecord]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> TRecord:
        return self.records[idx]

    def save(self, path: str | Path) -> None:
        """Pickle the database to *path*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self.records, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved {len(self.records)} records → {path}")

    @classmethod
    def load(cls, path: str | Path) -> "CellDatabase":
        """Load a previously saved database from *path*."""
        with open(Path(path), "rb") as fh:
            records: List[TRecord] = pickle.load(fh)
        print(f"Loaded {len(records)} records ← {path}")
        return cls(records)

    def sample(
        self,
        n: int = 1,
        *,
        as_records: bool = False,
        seed: Optional[int] = None,
        replace: bool = False,
        **kwargs: Any
    ) -> List[TCell] | List[TRecord]:
        """Draw *n* random cells from the database.

        Parameters
        ----------
        n :
            Number of cells to draw.
        as_records :
            If True, return the lightweight record objects instead of instantiated cells.
        seed :
            Optional RNG seed for reproducibility.
        replace :
            Allow sampling the same record more than once.
        **kwargs :
            Additional arguments passed to cell instantiation (e.g., `region`).

        Returns
        -------
        list[TCell] | list[TRecord]
        """
        rng = random.Random(seed)
        if replace:
            chosen = rng.choices(self.records, k=n)
        else:
            chosen = rng.sample(self.records, k=n)

        if as_records:
            return chosen
        
        return [self._record_to_cell(rec, **kwargs) for rec in chosen]
    