import numpy as np
from mpi4py import MPI
import ufl
from dolfinx import fem
from scipy.ndimage import distance_transform_edt


def reinitialize_level_set(phi, nsteps=100, dtau=None, tolerance=1e-3, verbose=True):
    """
    Reinitialize the level set function phi to have |∇φ| ≈ 1.
    
    CONVENTION: phi = -SDF where: 
    - phi > 0 → INSIDE material (solid)
    - phi < 0 → OUTSIDE material (void)
    - phi = 0 → interface
    
    Uses PDE-based reinitialization:  ∂φ/∂τ = sign(φ₀)(1 - |∇φ|)
    
    Parameters
    ----------
    phi : dolfinx.fem.Function
        Level set function to reinitialize (modified in-place)
    nsteps : int
        Maximum pseudo-time iterations (default: 100)
    dtau : float, optional
        Pseudo-time step.  If None, computed as 0.1 * h_min
    tolerance : float
        Stop when ||∇φ| - 1|_L2 < tolerance (default: 1e-3)
    verbose : bool
        Print convergence diagnostics
        
    Returns
    -------
    phi : dolfinx.fem.Function
        Reinitialized function (same object, modified in-place)
    diagnostics : dict
        Convergence information
    """
    V = phi.function_space
    msh = V.mesh
    comm = msh.comm
    
    # Store initial values and zero-level set position
    phi0_array = phi.x.array. copy()
    
    # Compute smoothing parameter
    h_min = _estimate_h_min(msh)
    eps_smooth = 2.0 * h_min  # Larger regularization for stability
    
    if dtau is None:
        dtau = 0.1 * h_min  # More aggressive than 0.01-0.02
    
    if verbose and comm.rank == 0:
        print(f"Reinitialization settings:")
        print(f"  h_min = {h_min:.6e}, eps = {eps_smooth:.6e}, dtau = {dtau:.6e}")
    
    # Compute initial gradient error
    initial_error = _compute_gradient_error(phi, eps_smooth)
    
    if verbose and comm.rank == 0:
        print(f"  Initial ||∇φ| - 1|_L2 = {initial_error:.6e}")
    
    # If already good, skip reinitialization
    if initial_error < tolerance:
        if verbose and comm.rank == 0:
            print("  Already well-initialized, skipping.")
        return phi, {
            'converged': True,
            'steps': 0,
            'final_error': initial_error,
            'initial_error': initial_error
        }
    
    # Create sign function (smoothed to avoid division by zero)
    sign_phi0 = phi0_array / np.sqrt(phi0_array**2 + eps_smooth**2)
    
    # Storage for best result
    best_error = initial_error
    best_phi = phi0_array.copy()
    stagnation_count = 0
    max_stagnation = 10
    
    # Temporary function for gradient computation
    grad_norm = fem.Function(V)
    
    for step in range(nsteps):
        # Compute |∇φ|
        _compute_gradient_norm(phi, grad_norm, eps_smooth)
        
        # Explicit Euler step:  φ^(n+1) = φ^n + Δτ · sign(φ₀) · (1 - |∇φ^n|)
        phi.x.array[:] += dtau * sign_phi0 * (1.0 - grad_norm.x.array)
        phi.x.scatter_forward()
        
        # Check convergence every 5 steps
        if step % 5 == 0 or step == nsteps - 1:
            current_error = _compute_gradient_error(phi, eps_smooth)
            
            if verbose and comm.rank == 0 and step % 10 == 0:
                print(f"  Step {step: 3d}: error = {current_error:.6e}")
            
            # Track best solution
            if current_error < best_error:
                best_error = current_error
                best_phi = phi.x.array. copy()
                stagnation_count = 0
                
                # Check convergence
                if best_error < tolerance:
                    if verbose and comm.rank == 0:
                        print(f"  Converged at step {step}")
                    break
            else:
                stagnation_count += 1
            
            # Detect divergence
            if current_error > 2.0 * best_error or stagnation_count >= max_stagnation:
                if verbose and comm.rank == 0:
                    print(f"  Stopped at step {step} (stagnation or divergence)")
                break
    
    # Restore best solution
    phi.x.array[:] = best_phi
    phi.x.scatter_forward()
    
    # CRITICAL: Preserve sign from original field to prevent interface drift
    # Use original phi0 sign with reinitialized magnitude
    magnitude = np.abs(phi. x.array)
    original_sign = np.sign(phi0_array)
    # Handle exact zeros (keep them as small but signed values)
    zero_mask = np.abs(phi0_array) < eps_smooth
    phi.x.array[: ] = original_sign * magnitude
    phi.x.array[zero_mask] = phi0_array[zero_mask]  # Preserve near-interface values
    phi.x.scatter_forward()
    
    final_error = _compute_gradient_error(phi, eps_smooth)
    
    if verbose and comm.rank == 0:
        print(f"  Final ||∇φ| - 1|_L2 = {final_error:.6e}")
        if final_error > initial_error: 
            print(f"  WARNING: Error increased!  Reinitialization may have failed.")
    
    diagnostics = {
        'converged': final_error < tolerance,
        'steps': step + 1,
        'initial_error': initial_error,
        'final_error': final_error
    }
    
    return phi, diagnostics


def reinitialize_sdf(sdf, nsteps=100, dtau=None, tolerance=1e-3, verbose=True):
    """
    Reinitialize a signed distance function (standard convention).
    
    CONVENTION:  SDF where:
    - SDF < 0 → INSIDE
    - SDF > 0 → OUTSIDE  
    - SDF = 0 → interface
    
    This is the OPPOSITE of reinitialize_level_set! 
    
    Parameters
    ----------
    sdf : dolfinx. fem.Function
        Signed distance function to reinitialize
    nsteps : int
        Maximum iterations
    dtau : float, optional
        Pseudo-time step
    tolerance : float
        Convergence tolerance
    verbose : bool
        Print diagnostics
        
    Returns
    -------
    sdf :  dolfinx.fem.Function
        Reinitialized SDF (modified in-place)
    diagnostics : dict
        Convergence info
    """
    # Same algorithm, but we need to flip sign convention
    # Temporarily negate to match level-set convention
    sdf.x.array[: ] = -sdf.x. array
    sdf.x. scatter_forward()
    
    # Reinitialize using level-set routine
    sdf, diag = reinitialize_level_set(sdf, nsteps, dtau, tolerance, verbose)
    
    # Flip back to SDF convention
    sdf.x.array[:] = -sdf.x.array
    sdf.x.scatter_forward()
    
    return sdf, diag


def _estimate_h_min(msh):
    """Estimate minimum cell diameter across all processes."""
    Vh = fem.functionspace(msh, ("DG", 0))
    h_func = fem.Function(Vh)
    h_expr = ufl.CellDiameter(msh)
    h_func.interpolate(fem.Expression(h_expr, Vh.element.interpolation_points()))
    
    local_min = np.min(h_func.x.array)
    global_min = msh.comm.allreduce(local_min, op=MPI.MIN)
    return global_min


def _compute_gradient_norm(phi, grad_norm_func, eps=1e-6):
    """
    Compute |∇φ| and store in grad_norm_func. 
    
    Uses regularization:  |∇φ| = sqrt(|∇φ|² + ε²)
    """
    V = grad_norm_func.function_space
    grad_phi = ufl.grad(phi)
    grad_mag_expr = ufl.sqrt(ufl.dot(grad_phi, grad_phi) + eps**2)
    
    expr = fem.Expression(grad_mag_expr, V.element.interpolation_points())
    grad_norm_func. interpolate(expr)


def _compute_gradient_error(phi, eps=1e-6):
    """
    Compute L2 error:  ||∇φ| - 1|_L2
    """
    V = phi. function_space
    grad_phi = ufl.grad(phi)
    grad_mag = ufl.sqrt(ufl. dot(grad_phi, grad_phi) + eps**2)
    
    error_form = (grad_mag - 1.0)**2 * ufl.dx
    local_error_sq = fem.assemble_scalar(fem.form(error_form))
    global_error_sq = V.mesh.comm.allreduce(local_error_sq, op=MPI.SUM)
    
    return np.sqrt(global_error_sq)


def diagnose_level_set_quality(phi, verbose=True):
    """
    Compute comprehensive diagnostics for level set quality.
    
    Parameters
    ----------
    phi : dolfinx.fem.Function
        Level set function to analyze
    verbose : bool
        Print results to console
        
    Returns
    -------
    dict
        Diagnostic metrics including gradient statistics and volume
    """
    V = phi.function_space
    msh = V.mesh
    comm = msh.comm
    
    h_min = _estimate_h_min(msh)
    eps = 2.0 * h_min
    
    # Gradient error
    grad_error = _compute_gradient_error(phi, eps)
    
    # Gradient statistics (pointwise)
    grad_norm_func = fem.Function(V)
    _compute_gradient_norm(phi, grad_norm_func, eps)
    
    local_min = np.min(grad_norm_func.x.array)
    local_max = np.max(grad_norm_func.x.array)
    local_mean = np.mean(grad_norm_func.x.array)
    
    grad_min = comm.allreduce(local_min, op=MPI.MIN)
    grad_max = comm. allreduce(local_max, op=MPI.MAX)
    
    # For mean, we need weighted average by number of DOFs
    n_dofs_local = grad_norm_func.x.array.size
    n_dofs_global = comm.allreduce(n_dofs_local, op=MPI.SUM)
    grad_mean = comm.allreduce(local_mean * n_dofs_local, op=MPI.SUM) / n_dofs_global
    
    # Volume (using smoothed Heaviside)
    from ufl import conditional, gt, lt, sin, pi as ufl_pi
    H_phi = conditional(
        gt(phi, eps), 1.0,
        conditional(
            lt(phi, -eps), 0.0,
            0.5 * (1.0 + phi/eps + sin(ufl_pi * phi / eps) / ufl_pi)
        )
    )
    volume_local = fem.assemble_scalar(fem.form(H_phi * ufl.dx))
    volume = comm.allreduce(volume_local, op=MPI.SUM)
    
    diagnostics = {
        'grad_norm_error_l2': grad_error,
        'grad_norm_min': grad_min,
        'grad_norm_max': grad_max,
        'grad_norm_mean': grad_mean,
        'volume': volume,
        'h_min': h_min,
        'regularization_eps': eps
    }
    
    if verbose and comm.rank == 0:
        print("\n=== Level Set Quality Diagnostics ===")
        print(f"  ||∇φ| - 1|_L2:  {grad_error:.6e}")
        print(f"  |∇φ| range:     [{grad_min:.6f}, {grad_max:.6f}]")
        print(f"  |∇φ| mean:      {grad_mean:.6f}")
        print(f"  Volume:         {volume:.6f}")
        print(f"  Mesh h_min:     {h_min:.6e}")
        print("=====================================\n")
    
    return diagnostics


def validate_sdf_property(phi, tolerance=0.1, verbose=True):
    """
    Validate that phi has the signed distance property |∇φ| ≈ 1.
    
    Parameters
    ----------
    phi :  dolfinx.fem.Function
        Level set to validate
    tolerance : float
        Maximum acceptable deviation (default: 0.1 = 10%)
    verbose : bool
        Print validation results
        
    Returns
    -------
    bool
        True if validation passes
    dict
        Diagnostic information
    """
    diag = diagnose_level_set_quality(phi, verbose=False)
    
    error = diag['grad_norm_error_l2']
    grad_min = diag['grad_norm_min']
    grad_max = diag['grad_norm_max']
    
    # Check criteria
    error_ok = error < tolerance
    range_ok = (0.8 <= grad_min) and (grad_max <= 1.2)
    
    passed = error_ok and range_ok
    
    if verbose and phi.function_space.mesh.comm.rank == 0:
        status = "PASS" if passed else "FAIL"
        print(f"\n=== SDF Validation:  {status} ===")
        print(f"  L2 error:  {error:.6e} {'✓' if error_ok else '✗'} (< {tolerance})")
        print(f"  Range:     [{grad_min:.4f}, {grad_max:.4f}] {'✓' if range_ok else '✗'} (≈ [0.8, 1.2])")
        print("=" * 35 + "\n")
    
    return passed, diag


# Backward compatibility aliases
def reinitialize_phi(phi, **kwargs):
    """Alias for reinitialize_level_set (phi = -SDF convention)."""
    return reinitialize_level_set(phi, **kwargs)
