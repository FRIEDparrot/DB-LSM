import numpy as np
from dolfinx import fem

from cellgen.sdf import reinitialize_level_set

def initialize_holes(phi0: fem.Function,
    L, W, hole_x, hole_y,
    H=0, hole_z = 1,
    radius=0.05, void_factors=1.0, dim=2) -> fem.Function:
    """
    Initialize a region with normalized distributed holes

    Must be placed at origin point (0, 0)
    :param phi0:
    :param L:
    :param W:
    :param H:
    :param hole_x:
    :param hole_y:
    :param hole_z:
    :param radius:
    :param void_factors:
    :param dim: dimension of the problem, currently only support 2D
    :return:
    """
    msh = phi0.function_space.mesh
    V = fem.functionspace(msh, ("P", 1))
    coords = V.tabulate_dof_coordinates()   # get the coordinates of the mesh points
    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2] if dim == 3 else np.zeros_like(x)
    void_factors= np.ones(3) * void_factors if isinstance(void_factors, (int, float)) else void_factors

    phi0.x.array[:] = 1.0  # initialize the level set function to be positive (outside the holes) 
    # auto compute the space needs for holes
    x_tot = hole_x * 2 * radius + (hole_x - 1) * radius * void_factors[0]
    y_tot = hole_y * 2 * radius + (hole_y - 1) * radius * void_factors[1]
    z_tot = hole_z * 2 * radius + (hole_z - 1) * radius * void_factors[2]  if dim == 3 else 0
    
    assert x_tot < L, f"Too many holes for the length L, total space needed: {x_tot}, available: {L}"
    assert y_tot < W, f"Too many holes for the height H, total space needed: {y_tot}, available: {W}"
    if dim == 3:
        assert z_tot < H, "Too many holes or too large radius for the given height H"

    hole_centers_x = np.linspace(L/2 - x_tot/2 + radius, L/2 + x_tot/2 - radius, hole_x)
    hole_centers_y = np.linspace(W / 2 - y_tot / 2 + radius, W / 2 + y_tot / 2 - radius, hole_y)
    for cx in hole_centers_x:
        for cy in hole_centers_y:
            if dim == 2:
                phi0.x.array[:] = np.minimum(phi0.x.array, np.sqrt((x - cx)**2 + (y - cy)**2) - radius)
            else:
                hole_centers_z = np.linspace(H / 2 - z_tot / 2 + radius, H / 2 + z_tot / 2-radius, hole_z)
                for cz in hole_centers_z:
                    phi0.x.array[:] = np.minimum(phi0.x.array, np.sqrt((x - cx)**2 + (y - cy)**2 + (z - cz)**2) - radius)
    phi0.x.scatter_forward()
    phi0 = reinitialize_level_set(phi0)
    return phi0