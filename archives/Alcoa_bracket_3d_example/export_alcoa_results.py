from __future__ import annotations

from pathlib import Path

import numpy as np
from dolfinx import fem

from cellgen.benchmarks import initialize_alcoa_bracket_3d
from cellgen.io import export_stl
from cellgen.problems import DensityLSMBestResult
from cellgen.problems.odelsm_problem import ODELSMResult


r"""
Export the saved ALCOA DBLSM and ODE-LSM best results as STL files.

The STL files are written into each method's own result directory.
"""


ROOT_DIR = Path(__file__).resolve().parent

DBLSM_RESULT_DIRS = (
    ROOT_DIR / "alcoa_beam_dblsm_vf_15_output",
    ROOT_DIR / "test_alcoa_beam_db_vf_15_output",
)
ODELSM_RESULT_DIRS = (
    ROOT_DIR / "alcoa_bracket_3d_odelsm_vf_15",
)
SIMP_RESULT_DIRS = (
    ROOT_DIR / "alcoa_bracket_3d_simp_vf_15",
)

DBLSM_FILENAMES = (
    "dblsm_best_result.npy",
)
ODELSM_FILENAMES = (
    "alcoa_bracket_3d_odelsm_best_result.npy",
    "odelsm_best_result.npy",
    "best_result.npy",
)
SIMP_FILENAMES = (
    "alcoa_bracket_3d_simp_best_result.npy",
    "simp_best_result.npy",
    "best_result.npy",
)


def _find_result_file(
    candidate_dirs: tuple[Path, ...],
    candidate_names: tuple[str, ...],
    label: str,
) -> Path:
    r"""Return the first existing result file from the configured candidates."""
    for result_dir in candidate_dirs:
        for filename in candidate_names:
            result_path = result_dir / filename
            if result_path.exists():
                return result_path
    searched = [
        str(result_dir / filename)
        for result_dir in candidate_dirs
        for filename in candidate_names
    ]
    raise FileNotFoundError(
        f"Could not find {label} result file. Searched: {searched}"
    )


def _load_best_result(path: Path) -> DensityLSMBestResult | ODELSMResult:
    r"""Load a pickled optimization result object stored in ``.npy`` format."""
    loaded = np.load(path, allow_pickle=True)
    result = loaded.item()
    if not isinstance(result, (DensityLSMBestResult, ODELSMResult)):
        raise TypeError(
            f"Unsupported result type at {path}: {type(result).__name__}"
        )
    return result


def _build_phi_function(phi_values: np.ndarray, V1: fem.FunctionSpace) -> fem.Function:
    r"""Rebuild the nodal level-set function from the stored result array."""
    phi = fem.Function(V1, name="phi_best")
    phi_array = np.asarray(phi_values, dtype=phi.x.array.dtype)
    if phi_array.shape != phi.x.array.shape:
        raise ValueError(
            "Stored phi shape does not match the reconstructed ALCOA function space: "
            f"{phi_array.shape} != {phi.x.array.shape}"
        )
    phi.x.array[:] = phi_array
    phi.x.scatter_forward()
    return phi


def _export_result_stl(result_path: Path, V1: fem.FunctionSpace) -> Path:
    r"""Export one saved result object to STL in the same directory."""
    result = _load_best_result(result_path)
    phi = _build_phi_function(result.phi, V1)
    stl_path = result_path.with_suffix(".stl")
    export_stl(phi=phi, filename=str(stl_path))
    return stl_path


def main() -> None:
    r"""Export DBLSM and ODE-LSM ALCOA best results to STL."""
    _, _, _, V1, _, _, _, _, _, _ = initialize_alcoa_bracket_3d()

    dblsm_result = _find_result_file(
        candidate_dirs=DBLSM_RESULT_DIRS,
        candidate_names=DBLSM_FILENAMES,
        label="DBLSM",
    )
    odelsm_result = _find_result_file(
        candidate_dirs=ODELSM_RESULT_DIRS,
        candidate_names=ODELSM_FILENAMES,
        label="ODE-LSM",
    )

    dblsm_stl = _export_result_stl(dblsm_result, V1)
    odelsm_stl = _export_result_stl(odelsm_result, V1)

    print(f"Exported DBLSM STL to {dblsm_stl}")
    print(f"Exported ODE-LSM STL to {odelsm_stl}")


if __name__ == "__main__":
    main()
