import ufl
from dolfinx import fem
import numpy as np 
import skfmm 
from scipy.interpolate import RegularGridInterpolator
from sympy.core import add

"""
This file includes the SDF operation functions, including: 

Fast marching sdf reinitialization 
Sussman's sdf reinitialization 
Helomoltz smoothing function 
"""

def compute_max_deviation(sdf: fem.Function):
    """
    Return the max deviation of ``|grad(sdf)|`` from 1.
    """
    V = fem.functionspace(sdf.function_space.mesh, ("P", 1))
    sdf_ = fem.Function(V)
    sdf_.interpolate(sdf)   # interpolate to CG space for gradient calculation 
    sdf_grad = fem.Function(V)
    
    eps = fem.Constant(sdf.function_space.mesh, 1e-6)
    grad_norm = ufl.sqrt(ufl.dot(ufl.grad(sdf_), ufl.grad(sdf_)) + eps**2)  # gradient on original sdf 
    norm_grad_sdf = fem.Expression(grad_norm, V.element.interpolation_points)
    
    sdf_grad.interpolate(norm_grad_sdf)
    dev = np.max(np.abs(sdf_grad.x.array - 1.0))
    return dev

def compute_gradient_variance(u: fem.Function) -> float:
    """Compute variance of gradient magnitude as a smoothness metric."""
    msh = u.function_space.mesh
    
    # Compute gradient
    grad_u = ufl.grad(u)
    grad_norm = ufl.sqrt(ufl.dot(grad_u, grad_u))
    
    # Project to DG0 for evaluation
    DG0 = fem.functionspace(msh, ("DG", 0))
    grad_norm_proj = fem.Function(DG0)
    grad_norm_expr = fem.Expression(grad_norm, DG0.element.interpolation_points)
    grad_norm_proj.interpolate(grad_norm_expr)
    
    # Return variance
    return np.var(grad_norm_proj.x.array)

def dof_array_to_grid(func:fem.Function, dim=2):
    """
    convert the fem function in rectangle mesh to structured grid array
    
    Convert DOF array of rectangle mesh to structured grid using lexicographic sorting

    Only work for CG1 space

    grid[i][j][k] corresponds to coordinate (x_coords[i], y_coords[j], z_coords[k])
    : x_coords : nx1 array of unique x coordinates
    : y_coords : ny1 array of unique y coordinates
    : z_coords : nz1 array of unique z coordinates (only for 3D)
    """
    V = func.function_space
    msh = V.mesh 
    x = msh.geometry.x 
    
    # Get unique coordinates (sorted) with rounding to avoid floating noise
    dof_coords = V.tabulate_dof_coordinates()
    coords_rounded = np.round(dof_coords, decimals=12)
    x_coords = np.unique(coords_rounded[:, 0])
    y_coords = np.unique(coords_rounded[:, 1])
    z_coords = np.unique(coords_rounded[:, 2]) if dim == 3 else None
    nx, ny = len(x_coords), len(y_coords) 
    nz = len(z_coords) if dim == 3 else 1
    
    # Verify it's a structured grid
    if (dim == 2 and len(x) != nx * ny) or (dim == 3 and len(x) != nx * ny * len(z_coords)):
        raise ValueError(f"Mesh is not structured (only rectangle grid is supported): {len(x)} vertices != {nx}×{ny}")
    
    values = func.x.array
    
    if dim == 2:
        grid = np.empty((nx, ny))
        x_to_i = {v: i for i, v in enumerate(x_coords)}
        y_to_j = {v: j for j, v in enumerate(y_coords)}
        for coord, val in zip(coords_rounded, values):
            i = x_to_i[coord[0]]
            j = y_to_j[coord[1]]
            grid[i, j] = val
        return grid, x_coords, y_coords
    else:
        grid = np.empty((nx, ny, nz))
        x_to_i = {v: i for i, v in enumerate(x_coords)}
        y_to_j = {v: j for j, v in enumerate(y_coords)}
        z_to_k = {v: k for k, v in enumerate(z_coords)}
        for coord, val in zip(coords_rounded, values):
            i = x_to_i[coord[0]]
            j = y_to_j[coord[1]]
            k = z_to_k[coord[2]]
            grid[i, j, k] = val
        return grid, x_coords, y_coords, z_coords

def reinitialize_sdf(
        sdf0: fem.Function,
        add_surrounding: bool = False,
        surrounding_val: float = 0.0,
):
    r"""
    Reinitialize the signed distance function using the fast marching method

    sdf is initialized on mesh.geometry.x

    Must be used only on a regular grid or structured mesh (rectangular mesh).

    returns:
        sdf_res: fem.Function, reinitialized signed distance function
    """
    V = sdf0.function_space
    msh = V.mesh
    dim = msh.topology.dim

    sdf_res = fem.Function(V)
    dof_coords = V.tabulate_dof_coordinates()

    if dim == 2:
        grid, x_coords, y_coords = dof_array_to_grid(sdf0, dim=2)
        dx = np.max(np.diff(x_coords))
        dy = np.max(np.diff(y_coords))

        if add_surrounding:
            # add surrounding void outside the region, so that the fast marching method can propagate the distance field correctly
            grid = np.pad(grid, pad_width=1, mode='constant', constant_values=surrounding_val)
            x_coords = np.concatenate(([x_coords[0] - dx], x_coords, [x_coords[-1] + dx]))
            y_coords = np.concatenate(([y_coords[0] - dy], y_coords, [y_coords[-1] + dy]))

        sdf_grid = skfmm.distance(grid, dx=[dx, dy])

        if add_surrounding:
            # cut the values outside the original region to restore original shape
            sdf_grid = sdf_grid[1:-1, 1:-1]
            x_coords = x_coords[1:-1]
            y_coords = y_coords[1:-1]

        interpolator = RegularGridInterpolator(
            (x_coords, y_coords), sdf_grid, bounds_error=False, fill_value=None
        )
        sdf_values = interpolator(dof_coords[:, :2])

    elif dim == 3:
        grid, x_coords, y_coords, z_coords = dof_array_to_grid(sdf0, dim=3)
        # using max like in 2D to avoid precision issues with min
        dx = np.max(np.diff(x_coords))
        dy = np.max(np.diff(y_coords))
        dz = np.max(np.diff(z_coords))

        if add_surrounding:
            grid = np.pad(grid, pad_width=1, mode='constant', constant_values=np.max(grid) + 1.0)
            x_coords = np.concatenate(([x_coords[0] - dx], x_coords, [x_coords[-1] + dx]))
            y_coords = np.concatenate(([y_coords[0] - dy], y_coords, [y_coords[-1] + dy]))
            z_coords = np.concatenate(([z_coords[0] - dz], z_coords, [z_coords[-1] + dz]))

        sdf_grid = skfmm.distance(grid, dx=[dx, dy, dz])

        if add_surrounding:
            # cut the values outside the original region
            sdf_grid = sdf_grid[1:-1, 1:-1, 1:-1]
            x_coords = x_coords[1:-1]
            y_coords = y_coords[1:-1]
            z_coords = z_coords[1:-1]

        # interpolate back to function
        interpolator = RegularGridInterpolator(
            (x_coords, y_coords, z_coords), sdf_grid, bounds_error=False, fill_value=None
        )
        sdf_values = interpolator(dof_coords[:, :3])
    else:
        raise ValueError(f"Unsupported dimension: {dim}")

    sdf_res.x.array[:] = sdf_values
    sdf_res.x.scatter_forward()
    return sdf_res

def reinitialize_level_set(
        phi0:fem.Function,
        add_surrounding: bool = True,
        nodal_mask:np.ndarray = None,
    ):
    r"""
    Reinitialize the level-set function using the fast marching method
    
    Note: sdf function is \phi < 0 inside the cell, > 0 outside the cell.
        so to re-initialize the sdf, we first negate the sdf function, 
        re-initialize it, then negate it back.

    :param phi0: input level-set function to be re-initialized, defined on the mesh geometry points
    :param add_surrounding: whether to add surrounding void outside the region.
    :param nodal_mask: mask when reinit the level-set, only reinitialize the nodes in the mask, others keep the same value as phi0
    """
    if nodal_mask is None:
        nodal_mask = np.ones_like(phi0.x.array, dtype=bool)
    phi_neg = phi0.copy()
    phi_neg.x.array[:] = -phi0.x.array[:]
    phi_neg.x. scatter_forward()

    # since we use -1.0 as level-set function
    sdf = reinitialize_sdf(phi_neg, add_surrounding=add_surrounding, surrounding_val=1.0)
    phi_res = fem.Function(phi0.function_space)
    phi_res.x.array[~nodal_mask] = phi0.x.array[~nodal_mask]
    phi_res.x.array[nodal_mask] = sdf.x.array[nodal_mask] * -1.0
    phi_res.x.scatter_forward()
    return phi_res

def normalize_levelset(
    phi,
    h_min:float,
    factor:float=3.0,
    nodal_mask:np.ndarray=None,
):
    """
    Normalize the level-set function to be in the range of (-1, 1)
        for better density mapping.

    :param phi:
    :param h_min:
    :param factor:
    :param nodal_mask: mask when reinit the level-set
    :return:
    """
    if nodal_mask is None:
        nodal_mask = np.ones_like(phi.x.array, dtype=bool)
    # reinitialize the level-set function to be a signed distance function
    phi_reinit = fem.Function(phi.function_space)
    phi_reinit.x.array[~nodal_mask] = phi.x.array[~nodal_mask] # keep phi as it is 
    phi_new = reinitialize_level_set(phi)
    phi_array = phi_new.x.array / (h_min * factor)
    phi_reinit.x.array[nodal_mask] = np.clip(phi_array[nodal_mask], -1.0, 1.0)
    phi_reinit.x.scatter_forward()
    return phi_reinit

# def reinitialize_sdf_fast(
#     phi0:fem.Function,
#     tolerance=1.0e-3, 
#     max_iterations=500, 
#     verbose=False, 
#     writefile=None):
#     r"""
#     Reinitialize the level-se function using Sussman's method
#         given by https://doi.org/10.1006/jcph.1994.1155
#     Note: the level-set function is \phi > 0 inside the cell, < 0 outside the cell.
#         so to re-initialize the sdf, use 
    
#     make iteration by solving the variational problem
#     """
#     V0  = phi0.function_space
#     msh = V0.mesh
#     h_min = min_mesh_size(msh)
    
#     # smoothed sign function (should use better epsilon value)
#     S = smoothed_sign_function(phi0, epsilon=1.5 * h_min) 
#     dtau = 0.3 * h_min  # time step size  
    
#     phi = phi0.copy() # current sdf function
#     if writefile is not None:
#         xdmf = io.XDMFFile(MPI.COMM_WORLD, writefile, "w")
#         xdmf.write_mesh(msh)
#         xdmf.write_function(phi, 0.0)
    
#     # for DG0, grad is zero inside each element, so we use DG1 space to compute grad 
#     grad_phi = ufl.grad(phi)
#     norm_grad_phi = ufl.sqrt(ufl.dot(grad_phi, grad_phi) + 1e-6**2)  # add small number to avoid zero division
    
#     # use u as the solution for the next time step, sdf as the current sdf
#     for iters in range(max_iterations):
#         phi_old = phi.copy()
#         phi.x.array[:] = phi_old.x.array[:] + dtau * S.x.array[:] * (1.0 - norm_grad_phi.x.array)
#         phi.x.scatter_forward()
#         # compute the max change
#         dev = max_deviation(phi)
#         max_change = np.max(np.abs(phi.x.array - phi_old.x.array))
#         if verbose:
#             print(f"iteration: {iters}, max change: {max_change}, deviation: {dev}")
                
#         if writefile is not None:
#             phi_res.interpolate(phi)
#             xdmf.write_function(phi_res, (iters + 1) * dtau)
        
#         if max_change < tolerance:
#             break
#     if iters + 1 == max_iterations:
#         print("Reinitialization did not converge within the maximum number of iterations. difference: {}".format(max_change))
    
#     phi_res = fem.Function(V0)
#     phi_res.interpolate(phi) # map back to original function space  
#     return phi_res

