import numpy as np
from mpi4py import MPI
import ufl
from dolfinx import fem
from scipy.ndimage import distance_transform_edt

def reinitialize_sdf(sdf, nsteps=20, dtau=None):
    """
    Reinitialize a standard SDF into an approximate signed distance function
    by solving: phi_tau = sign(phi0)*(1 - |grad phi|).
    
    Convention: SDF < 0 inside, SDF > 0 outside (standard SDF convention).

    Parameters
    ----------
    sdf : dolfinx.fem.Function
        Current SDF function (negative inside, positive outside).
        Will be overwritten in-place.
    nsteps : int
        Number of explicit pseudo-time steps (default: 20).
    dtau : float or None
        Pseudo-time step size. If None, auto-selected based on mesh size.

    Returns
    -------
    sdf : dolfinx.fem.Function
        Reinitialized SDF (same object, updated in-place).
    """
    return _reinitialize_field(sdf, nsteps=nsteps, dtau=dtau, positive_inside=False)


def _estimate_h_min(msh):
    """
    Estimate minimal cell diameter on this process.
    """
    Vh = fem.functionspace(msh, ("DG", 0))
    h_func = fem.Function(Vh)
    h_expr = ufl.CellDiameter(msh)
    h_func.interpolate(fem.Expression(h_expr, Vh.element.interpolation_points()))
    local_min = np.min(h_func.x.array)
    # global minimum
    comm = msh.comm
    h_min = comm.allreduce(local_min, op=MPI.MIN)
    return h_min


def reinitialize_level_set(phi, nsteps=50, dtau=None):
    """
    Reinitialize the level set function phi to an approximate signed-distance function.
    
    IMPORTANT CONVENTION: phi = -SDF, where:
    - phi > 0 means INSIDE material (solid region)
    - phi < 0 means OUTSIDE material (void region)
    - phi = 0 is the interface
    
    This is the OPPOSITE of standard SDF convention!
    
    The reinitialization equation is:
        phi_tau = sign(phi0) * (1 - |grad phi|)
    
    which preserves the sign of phi while making |grad phi| ≈ 1.

    Parameters
    ----------
    phi : dolfinx.fem.Function
        Level set function with convention phi = -SDF.
        Positive inside material, negative outside.
        Overwritten in-place with reinitialized values.
    nsteps : int
        Number of pseudo-time steps (default: 50).
    dtau : float or None
        Pseudo-time step size. If None, automatically chosen based on mesh size.

    Returns
    -------
    phi : dolfinx.fem.Function
        Reinitialized level-set (same object, updated in-place).
    """
    return _reinitialize_field(phi, nsteps=nsteps, dtau=dtau, positive_inside=True)


def _reinitialize_field(field, nsteps, dtau, positive_inside):
    """
    Shared reinitialization routine used by both SDF and phi=-SDF conventions.
    """
    V = field.function_space
    msh = V.mesh

    # Reference copy phi0 (sign is frozen during reinit)
    phi0 = fem.Function(V)
    phi0.x.array[:] = field.x.array.copy()
    sign_template = np.sign(phi0.x.array)

    best_values = sign_template * np.abs(field.x.array)
    best_error = _grad_norm_error(field)

    if _distance_transform_reinit(field, positive_inside):
        transform_error = _grad_norm_error(field)
        if transform_error < best_error:
            best_error = transform_error
            best_values = sign_template * np.abs(field.x.array)
        else:
            field.x.array[:] = best_values
            field.x.scatter_forward()

    # Choose dtau if not given: scale with mesh size (small factor for stability)
    if dtau is None:
        h_min = _estimate_h_min(msh)
        dtau = 0.02 * h_min  # Conservative CFL-like condition

    eps = 1e-6
    interpolation_pts = V.element.interpolation_points()

    # Precompute sign(phi0)
    sign_phi0 = fem.Function(V)
    sign_phi0.x.array[:] = phi0.x.array / np.sqrt(phi0.x.array ** 2 + eps)

    # Workspace for gradient norm
    grad_norm_fn = fem.Function(V)
    grad_norm_expr = ufl.sqrt(ufl.inner(ufl.grad(field), ufl.grad(field)) + eps)

    field.x.scatter_forward()

    for _ in range(nsteps):
        grad_norm_fn.interpolate(fem.Expression(grad_norm_expr, interpolation_pts))
        field.x.array[:] += dtau * sign_phi0.x.array * (1.0 - grad_norm_fn.x.array)
        field.x.scatter_forward()

        current_error = _grad_norm_error(field)
        if current_error < best_error:
            best_error = current_error
            best_values = sign_template * np.abs(field.x.array)
        elif current_error > best_error * 1.05:
            break

    magnitude = np.abs(best_values)
    signed_values = np.zeros_like(best_values)
    pos_mask = sign_template > 0
    neg_mask = sign_template < 0
    signed_values[pos_mask] = magnitude[pos_mask] + 1e-12
    signed_values[neg_mask] = -(magnitude[neg_mask] + 1e-12)
    field.x.array[:] = signed_values
    field.x.scatter_forward()
    return field


def _distance_transform_reinit(field, positive_inside):
    """
    Fast path for structured meshes using SciPy's distance transform.
    Returns True if successful, False to fall back to iterative scheme.
    """
    V = field.function_space
    gdim = V.mesh.geometry.dim
    if gdim != 2:
        return False

    coords = V.tabulate_dof_coordinates()[:, :gdim]
    x_unique = np.unique(np.round(coords[:, 0], decimals=12))
    y_unique = np.unique(np.round(coords[:, 1], decimals=12))

    # Structured grid check
    if x_unique.size * y_unique.size != coords.shape[0] or x_unique.size < 2 or y_unique.size < 2:
        return False

    # Map coordinates to grid indices
    xi = np.searchsorted(x_unique, np.round(coords[:, 0], decimals=12))
    yi = np.searchsorted(y_unique, np.round(coords[:, 1], decimals=12))

    grid = np.empty((y_unique.size, x_unique.size), dtype=np.float64)
    grid[yi, xi] = field.x.array

    inside = grid >= 0.0 if positive_inside else grid <= 0.0
    sampling = (y_unique[1] - y_unique[0], x_unique[1] - x_unique[0])

    dist_out = distance_transform_edt(~inside, sampling=sampling)
    dist_in = distance_transform_edt(inside, sampling=sampling)

    if positive_inside:
        signed_grid = dist_in - dist_out
    else:
        signed_grid = dist_out - dist_in

    signed_grid[np.isclose(grid, 0.0, atol=1e-14)] = 0.0
    field.x.array[:] = signed_grid[yi, xi]
    field.x.scatter_forward()
    return True


def _grad_norm_error(field):
    V = field.function_space
    grad_phi = ufl.grad(field)
    grad_norm = ufl.sqrt(ufl.inner(grad_phi, grad_phi) + 1e-12)
    error_form = (grad_norm - 1.0) ** 2 * ufl.dx
    error_sq = fem.assemble_scalar(fem.form(error_form))
    return np.sqrt(V.mesh.comm.allreduce(error_sq, op=MPI.SUM))
