from __future__ import annotations

import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from cellgen.cells.data.strut_data_2d import (
    get_center_cross_data_2d,
    get_center_diamond_data_2d,
    get_cell_strut_data_2d,
    get_diamond_data_2d,
    get_face_center_strut_data_2d,
    get_hexagon_star_data_2d,
    get_inner_square_data_2d,
    get_octagon_spoke_data_2d,
    get_quad_contact_ladder_data_2d,
    get_rect_pivot_data_2d,
    get_square_strut_data_2d,
    get_triangle_lattice_data_2d,
    get_triple_contact_web_data_2d,
)
from cellgen.cells.data.strut_data_3d import (
    get_cube_data,
    get_face_centered_cubic_data,
    get_enhanced_voxel_data,
    get_kelvin_data,
    get_octahedron_data,
    get_octet_truss_data,
    get_star_cube_data,
    get_tesseract_data,
    get_tetrahedron_data,
    get_vintiles_data,
    get_volume_center_data,
)
from cellgen.cells import StrutCell
from cellgen.utils import Region
from cellgen.cells.database.db_base import CellDatabase

"""
lattice_db.py
================
Build, persist, and sample a database of 2-D and 3D StrutCell objects.

Each cell is stored as a lightweight ``CellRecord`` (name + params + arrays).
``StrutCell`` objects are reconstructed on demand so we never pickle live
gmsh / FEniCSx state.

Typical usage
-------------
Build once and save:

    from lattice_db_2d import LatticeDatabase
    db = LatticeDatabase.build()
    db.save("lattice_db_2d.pkl")

Load and sample two random cells:

    db = LatticeDatabase.load("lattice_db_2d.pkl")
    cell_a, cell_b = db.sample(2)          # returns StrutCell objects
    records        = db.sample(2, as_records=True)   # returns CellRecord objects
"""

# ---------------------------------------------------------------------------
# CellRecord – lightweight, picklable descriptor of one lattice instance
# ---------------------------------------------------------------------------

@dataclass
class StrutCellRecord:
    """Picklable descriptor of a single lattice cell instance.

    Attributes
    ----------
    name : str
        Human-readable identifier, e.g. ``"cell_strut_t0.20"``.
    family : str
        Base topology name without parameter suffixes.
    params : dict
        Parameter values used to generate this instance (empty for fixed cells).
    points : np.ndarray
        Shape ``(n_pts, 2)``.  Node coordinates in ``[0, 1]^2``.
    grid : np.ndarray
        Shape ``(n_struts, 2)``.  Pairs of node indices defining each strut.
    """
    name:   str
    family: str
    params: Dict[str, Any]
    points: np.ndarray
    grid:   np.ndarray

    # ------------------------------------------------------------------
    def to_strut_cell(self, region: Optional[Region] = None) -> StrutCell:
        """Reconstruct a ``StrutCell`` from this record.

        Parameters
        ----------
        region : Region, optional
            Target spatial domain.  Defaults to the unit square ``[0,1]^2``.
        """
        if region is None:
            region = Region([0.0, 0.0], [1.0, 1.0], dim=2)
        return StrutCell(region=region, points=self.points, grid=self.grid)

    def __repr__(self) -> str:
        param_str = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return (
            f"CellRecord(name={self.name!r}, "
            f"n_pts={len(self.points)}, n_struts={len(self.grid)}"
            + (f", params=[{param_str}]" if self.params else "")
            + ")"
        )


# ---------------------------------------------------------------------------
# Parameter grids for each parametric family
# ---------------------------------------------------------------------------

def _t_grid(lo: float, hi: float, n: int = 5) -> List[float]:
    """Uniformly-spaced parameter values strictly inside ``(lo, hi)``."""
    return list(np.linspace(lo, hi, n + 2)[1:-1])


# (family_name, generator_fn, params_grid)
# params_grid is a list of dicts; {} means the cell has no free parameters.
STRUT_SPECS_2D: List[Tuple[str, Any, List[Dict[str, Any]]]] = [
    # ---- fixed topology (single instance each) ----
    ("square",          get_square_strut_data_2d,      [{}]),
    ("face_center",    get_face_center_strut_data_2d,  [{}]),
    ("center_cross",    get_center_cross_data_2d,      [{}]),

    # ---- parametric topologies (sweep over t) ----
    (
        "cell_strut",
        get_cell_strut_data_2d,
        [{"t": t} for t in _t_grid(0.0, 0.5, n=4)],      # 4 interior pts
    ),
    (
        "diamond",
        get_diamond_data_2d,
        [{"t": t} for t in _t_grid(0.0, 1.0, n=5)],
    ),
    (
        "rect_pivot",
        get_rect_pivot_data_2d,
        [{"t": t} for t in _t_grid(0.0, 0.5, n=4)],
    ),
    (
        "inner_square",
        get_inner_square_data_2d,
        [{"t": t} for t in _t_grid(0.0, 0.5, n=4)],
    ),
    (
        "hexagon_star",
        get_hexagon_star_data_2d,
        [{"t": t} for t in _t_grid(0.0, 0.5, n=4)],
    ),
    (
        "triangle_lattice",
        get_triangle_lattice_data_2d,
        [{"t": t} for t in _t_grid(0.0, 1.0, n=5)],
    ),
    (
        "octagon_spoke",
        get_octagon_spoke_data_2d,
        [{"t": t} for t in _t_grid(0.0, 0.5, n=4)],
    ),
    (
        "center_diamond",
        get_center_diamond_data_2d,
        [{"t": t} for t in _t_grid(0.0, 0.5, n=4)],
    ),
    (
        "triple_contact_web",
        get_triple_contact_web_data_2d,
        [{"t": t} for t in _t_grid(0.0, 0.5, n=4)],
    ),
    (
        "quad_contact_ladder",
        get_quad_contact_ladder_data_2d,
        # valid range is (0, 0.25)
        [{"t": t} for t in _t_grid(0.0, 0.25, n=4)],
    ),
]

# 3-D families are fixed-topology records, so each spec has an empty parameter
# list. Exclude lattices that are not mirror-symmetric with respect to both the
# ``y`` and ``z`` planes.
STRUT_SPECS_3D: List[Tuple[str, Any, List[Dict[str, Any]]]] = [
    ("cube", get_cube_data, [{}]),
    ("octahedron", get_octahedron_data, [{}]),
    ("octet_truss", get_octet_truss_data, [{}]),
    ("kelvin", get_kelvin_data, [{}]),
    ("star_cube", get_star_cube_data, [{}]),
    ("enhanced_voxel", get_enhanced_voxel_data, [{}]),
    ("tesseract", get_tesseract_data, [{}]),
    ("vintiles", get_vintiles_data, [{}]),
    ("fcc", get_face_centered_cubic_data, [{}]),
    ("volume_center", get_volume_center_data, [{}]),
]



# ---------------------------------------------------------------------------
# LatticeDatabase
# ---------------------------------------------------------------------------

class StrutLatticeDatabase(CellDatabase[StrutCellRecord, StrutCell]):
    """In-memory database of 2-D and 3-D lattice cell records with persistence helpers.

    Attributes
    ----------
    records : list[StrutCellRecord]
        All stored cell records.
    """

    def __init__(self, records: List[StrutCellRecord]) -> None:
        self.records = records

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        specs: List[Tuple[str, Any, List[Dict[str, Any]]]] = STRUT_SPECS_2D,
        extra_specs: Optional[List[Tuple[str, Any, List[Dict[str, Any]]]]] = None,
        verbose: bool = True,
    ) -> StrutLatticeDatabase:
        """Generate all cells from ``_CELL_SPECS`` and return a new database.

        Parameters
        ----------
        extra_specs :
            Additional ``(family, fn, params_list)`` tuples to append.
        verbose :
            Print a summary line for each generated cell.
        """
        if extra_specs:
            specs.extend(extra_specs)

        records: List[StrutCellRecord] = []
        for family, fn, params_list in specs:
            for params in params_list:
                try:
                    points, grid = fn(**params)
                except Exception as exc:
                    print(f"  [skip] {family}({params}): {exc}")
                    continue

                # Build a readable name that encodes the parameters
                if params:
                    param_str = "_".join(f"{k}{v:.2f}" for k, v in params.items())
                    name = f"{family}_{param_str}"
                else:
                    name = family

                rec = StrutCellRecord(
                    name=name,
                    family=family,
                    params=dict(params),
                    points=np.array(points, dtype=float),
                    grid=np.array(grid, dtype=int),
                )
                records.append(rec)
                if verbose:
                    print(f"  + {rec}")

        if verbose:
            print(f"\nTotal cells: {len(records)}")
        return cls(records)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Pickle the database to *path*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self.records, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved {len(self.records)} records → {path}")

    @classmethod
    def load(cls, path: str | Path) -> StrutLatticeDatabase:
        """Load a previously saved database from *path*."""
        with open(Path(path), "rb") as fh:
            records: List[StrutCellRecord] = pickle.load(fh)
        print(f"Loaded {len(records)} records ← {path}")
        return cls(records)

    # ------------------------------------------------------------------
    # Querying / sampling
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> StrutCellRecord:
        return self.records[idx]

    def sample(
        self,
        n: int = 1,
        *,
        as_records: bool = False,
        region: Optional[Region] = None,
        seed: Optional[int] = None,
        replace: bool = False,
    ) -> List[StrutCell] | List[StrutCellRecord]:
        """Draw *n* random cells from the database.

        Parameters
        ----------
        n :
            Number of cells to draw.
        as_records :
            If ``True``, return ``CellRecord`` objects instead of
            ``StrutCell`` instances.
        region :
            Spatial domain for the reconstructed ``StrutCell``.
            Defaults to the unit square.
        seed :
            Optional RNG seed for reproducibility.
        replace :
            Allow sampling the same record more than once.

        Returns
        -------
        list[StrutCell] | list[StrutCellRecord]
        """
        rng = random.Random(seed)
        if replace:
            chosen = rng.choices(self.records, k=n)
        else:
            chosen = rng.sample(self.records, k=n)

        if as_records:
            return chosen
        return [rec.to_strut_cell(region=region) for rec in chosen]

    def filter_by_family(self, family: str) -> StrutLatticeDatabase:
        """Return a sub-database containing only cells of a given topology."""
        return StrutLatticeDatabase([r for r in self.records if r.family == family])

    def summary(self) -> None:
        """Print a breakdown of cell counts by family."""
        from collections import Counter
        counts = Counter(r.family for r in self.records)
        print(f"{'Family':<25}  {'Count':>5}")
        print("-" * 33)
        for fam, cnt in sorted(counts.items()):
            print(f"  {fam:<23}  {cnt:>5}")
        print("-" * 33)
        print(f"  {'TOTAL':<23}  {len(self.records):>5}")


# ---------------------------------------------------------------------------
# CLI convenience: ``python lattice_db_2d.py [output_path]``
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("lattice_db_2d.pkl")
    db = StrutLatticeDatabase.build(verbose=True)
    db.summary()
    db.save(out)

    # Quick smoke-test: sample 2 cells and print their strut counts
    print("\nSample check (2 random cells):")
    for rec in db.sample(2, as_records=True, seed=42):
        print(f"  {rec.name}: {len(rec.points)} nodes, {len(rec.grid)} struts")
