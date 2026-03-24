import numpy as np
from scipy.ndimage import label, binary_opening

def clean_protrusions(solid: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    struct = np.ones((kernel_size, kernel_size), dtype=bool)
    return binary_opening(solid, structure=struct)

def remove_floating_structures(
    phi: np.ndarray,           # DG0 field reshaped to (ny, nx) for 2D
    isovalue: float = -0.1,    # dilated threshold
    min_volume_fraction: float = 0.01,  # islands smaller than this × total solid are removed
    fixed_cells: np.ndarray | None = None,  # boolean (ny, nx), True where BCs are applied
) -> tuple[np.ndarray, int]:
    """
    Returns cleaned binary solid mask and number of islands removed.
    fixed_cells marks cells that must be kept regardless of component size
    (load application points, support nodes).
    """
    solid = phi > isovalue                          # binary mask
    structure = np.ones((3, 3), dtype=int)          # 8-connectivity
    labelled, n_components = label(solid, structure=structure)

    if n_components <= 1:
        return solid, 0                             # no islands

    total_solid = np.sum(solid)
    min_cells = max(1, int(min_volume_fraction * total_solid))

    keep = np.zeros(n_components + 1, dtype=bool)  # index 0 = void, skip
    for comp_id in range(1, n_components + 1):
        comp_mask = labelled == comp_id
        # keep if large enough
        if np.sum(comp_mask) >= min_cells:
            keep[comp_id] = True
        # keep unconditionally if it contains a fixed (BC) cell
        if fixed_cells is not None and np.any(comp_mask & fixed_cells):
            keep[comp_id] = True

    cleaned = keep[labelled]                        # vectorised label → bool
    n_removed = n_components - int(np.sum(keep[1:]))
    return cleaned, n_removed
