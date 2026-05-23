import numpy as np
from dolfinx import fem

from cellgen.sdf import reinitialize_level_set
from cellgen.utils import Region

def _check_hole_gen_params(region:Region, holes, void_factors)->tuple[np.ndarray, np.ndarray]:
    dim = region.dim
    holes = np.ones(dim, dtype=int) * holes if isinstance(holes, int) else holes
    void_factors = np.ones(dim) * void_factors if isinstance(void_factors, (int, float)) else void_factors
    assert len(holes) == dim, f"Holes should be an integer or a list/array of length equal to the dimension ({dim})"
    assert len(void_factors) == dim, f"Void factors should be an integer/float or a list/array of length equal to the dimension ({dim})"
    return np.asarray(holes, dtype=int), np.asarray(void_factors, dtype=float)

def initialize_holes(
    phi0: fem.Function,
    region: Region,
    holes: int|np.ndarray,
    void_factors:float|np.ndarray=1.0,
    radius: float=0.05,
) -> fem.Function:
    """
    Initialize a region with distributed holes.

    :param phi0: level set function to be initialized, should be defined on the whole domain
    :param region: target region to place the holes
    :param holes: number of holes in each dimension, e.g. (6, 2) for 6 holes in x and 2 holes in y.
        Can also be a single integer to specify the same number of holes in all dimensions.
    :param void_factors: spacing scale between neighboring holes, in units of radius
    :param radius: radius of the holes to be placed
    """
    dim = region.dim
    holes, void_factors = _check_hole_gen_params(region, holes, void_factors)

    coords = phi0.function_space.tabulate_dof_coordinates()
    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2] if dim == 3 else np.zeros_like(x)

    in_region = (
        (x >= region.xmin) & (x <= region.xmax) &
        (y >= region.ymin) & (y <= region.ymax)
    )
    if dim == 3:
        in_region &= (z >= region.zmin) & (z <= region.zmax)
    
    deltas = region.deltas
    totals = holes * 2.0 * radius + (holes - 1) * radius * void_factors

    assert np.all(totals < deltas), (
        f"Too many holes or too large radius for region {region}. "
        f"Required span: {totals}, available: {deltas}"
    )

    center = np.asarray(region.center, dtype=float)
    hole_centers_x = np.linspace(
        center[0] - totals[0] / 2 + radius,
        center[0] + totals[0] / 2 - radius,
        holes[0],
    )
    hole_centers_y = np.linspace(
        center[1] - totals[1] / 2 + radius,
        center[1] + totals[1] / 2 - radius,
        holes[1],
    )
    for cx in hole_centers_x:
        for cy in hole_centers_y:
            if dim == 2:
                hole_sdf = np.sqrt((x - cx)**2 + (y - cy)**2) - radius
                phi0.x.array[in_region] = np.minimum(phi0.x.array[in_region], hole_sdf[in_region])
            else:
                hole_centers_z = np.linspace(
                    center[2] - totals[2] / 2 + radius,
                    center[2] + totals[2] / 2 - radius,
                    holes[2],
                )
                for cz in hole_centers_z:
                    hole_sdf = np.sqrt((x - cx)**2 + (y - cy)**2 + (z - cz)**2) - radius
                    phi0.x.array[in_region] = np.minimum(phi0.x.array[in_region], hole_sdf[in_region])
    phi0.x.scatter_forward()
    return phi0
