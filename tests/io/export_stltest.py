from __future__ import annotations

from pathlib import Path

import numpy as np
from dolfinx import fem

from cellgen.benchmarks import initialize_alcoa_bracket_3d
from cellgen.io import export_stl
from cellgen.problems import DensityLSMBestResult


def _load_best_result(result_path: Path) -> DensityLSMBestResult:
    r"""Load the stored DBLSM best-result object from ``.npy``."""
    loaded = np.load(result_path, allow_pickle=True)
    return loaded.item()


def main() -> Path:
    r"""Export the saved ALCOA DBLSM level-set result as STL."""
    script_dir = Path(__file__).resolve().parent
    local_result_path = script_dir / "dblsm_best_result.npy"

    result_path = local_result_path
    best_result = _load_best_result(result_path)

    _, _, _, V1, _, phi0, _, _, _, _ = initialize_alcoa_bracket_3d()
    phi = fem.Function(V1, name="phi_best")
    phi.x.array[:] = np.asarray(best_result.phi, dtype=phi.x.array.dtype)

    output_path = script_dir / "dblsm_best_result.stl"
    export_stl(phi=phi, filename=str(output_path), method="auto")
    return output_path


if __name__ == "__main__":
    written = main()
    print(f"Exported STL to {written}")
