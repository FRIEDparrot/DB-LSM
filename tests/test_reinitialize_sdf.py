"""
Comprehensive tests for SDF and level set reinitialization functions.

This test file validates:
1. reinitialize_sdf: Standard SDF (negative inside, positive outside)
2. reinitialize_level_set: phi = -SDF convention (positive inside, negative outside)
"""

import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem, io
import ufl
from pathlib import Path

from cellgen.utils.level_set_helper import reinitialize_sdf, reinitialize_level_set


def compute_grad_norm_L2(phi):
    """
    Compute the L2 norm of (|grad phi| - 1) to measure how close phi is to a distance function.
    
    For a perfect signed distance function, |grad phi| = 1 everywhere, so this should be near 0.
    """
    V = phi.function_space
    msh = V.mesh
    
    grad_phi = ufl.grad(phi)
    grad_norm = ufl.sqrt(ufl.inner(grad_phi, grad_phi))
    
    # L2 norm of deviation from unit gradient
    error_form = (grad_norm - 1.0)**2 * ufl.dx
    error_sq = fem.assemble_scalar(fem.form(error_form))
    
    # Global sum across processes
    error_sq_global = msh.comm.allreduce(error_sq, op=MPI.SUM)
    
    return np.sqrt(error_sq_global)


def test_reinitialize_sdf_circle():
    """
    Test reinitialize_sdf with a standard SDF (negative inside circle, positive outside).
    """
    if MPI.COMM_WORLD.rank == 0:
        print("\n" + "="*70)
        print("TEST 1: reinitialize_sdf with standard SDF (circle)")
        print("="*70)
    
    # Create mesh
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 40, 40)
    V = fem.functionspace(msh, ("CG", 1))
    
    # Create a circle SDF then distort it slightly
    # Standard SDF convention: negative inside, positive outside
    R = 0.3
    cx, cy = 0.5, 0.5
    
    def circle_sdf_distorted(x):
        """Circle SDF distorted by a smooth function - not quite a distance function"""
        dist = np.sqrt((x[0] - cx)**2 + (x[1] - cy)**2)
        sdf = dist - R
        # Add small smooth distortion (doesn't change sign, just gradient magnitude)
        return sdf * (1.0 + 0.2 * np.sin(5.0 * dist))
    
    sdf = fem.Function(V, name="sdf")
    sdf.interpolate(circle_sdf_distorted)
    
    # Store initial values for comparison
    sdf_initial = fem.Function(V)
    sdf_initial.x.array[:] = sdf.x.array.copy()
    
    # Check gradient norm before reinitialization
    err_before = compute_grad_norm_L2(sdf)
    if MPI.COMM_WORLD.rank == 0:
        print(f"Before reinit: L2 error of |grad sdf| - 1 = {err_before:.6e}")
        print(f"Before reinit: SDF range = [{sdf.x.array.min():.3f}, {sdf.x.array.max():.3f}]")
    
    # Reinitialize with auto dtau
    sdf_reinit = reinitialize_sdf(sdf, nsteps=30, dtau=None)
    
    # Check gradient norm after reinitialization
    err_after = compute_grad_norm_L2(sdf_reinit)
    if MPI.COMM_WORLD.rank == 0:
        print(f"After reinit:  L2 error of |grad sdf| - 1 = {err_after:.6e}")
        print(f"After reinit:  SDF range = [{sdf.x.array.min():.3f}, {sdf.x.array.max():.3f}]")
    
    # Assertions
    assert err_after < err_before, f"Reinitialization should reduce gradient error: {err_after} vs {err_before}"
    assert err_after < 0.2, f"Gradient error too large: {err_after}"
    
    # Check sign preservation
    assert sdf.x.array.min() < 0, "Should have negative values inside"
    assert sdf.x.array.max() > 0, "Should have positive values outside"
    
    if MPI.COMM_WORLD.rank == 0:
        print("✓ Test passed: reinitialize_sdf preserves sign and improves gradient")
    
    return sdf_reinit, sdf_initial


def test_reinitialize_level_set_circle():
    """
    Test reinitialize_level_set with phi = -SDF convention (positive inside, negative outside).
    """
    if MPI.COMM_WORLD.rank == 0:
        print("\n" + "="*70)
        print("TEST 2: reinitialize_level_set with phi = -SDF (circle)")
        print("="*70)
    
    # Create mesh
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 40, 40)
    V = fem.functionspace(msh, ("CG", 1))
    
    # Create phi = -SDF with some distortion
    R = 0.3
    cx, cy = 0.5, 0.5
    
    def phi_distorted(x):
        """phi = -SDF convention: positive inside circle, negative outside, with distortion"""
        dist = np.sqrt((x[0] - cx)**2 + (x[1] - cy)**2)
        sdf = dist - R
        phi = -sdf  # Flip sign: positive inside
        # Add distortion
        return phi * (1.0 + 0.2 * np.sin(5.0 * dist))
    
    phi = fem.Function(V, name="phi")
    phi.interpolate(phi_distorted)
    
    # Store initial values
    phi_initial = fem.Function(V)
    phi_initial.x.array[:] = phi.x.array.copy()
    
    # Check gradient norm before reinitialization
    err_before = compute_grad_norm_L2(phi)
    if MPI.COMM_WORLD.rank == 0:
        print(f"Before reinit: L2 error of |grad phi| - 1 = {err_before:.6e}")
        print(f"Before reinit: phi range = [{phi.x.array.min():.3f}, {phi.x.array.max():.3f}]")
        print(f"Convention check: phi > 0 inside (material), phi < 0 outside (void)")
    
    # Reinitialize with automatic dtau selection
    phi_reinit = reinitialize_level_set(phi, nsteps=30, dtau=None)
    
    # Check gradient norm after reinitialization
    err_after = compute_grad_norm_L2(phi_reinit)
    if MPI.COMM_WORLD.rank == 0:
        print(f"After reinit:  L2 error of |grad phi| - 1 = {err_after:.6e}")
        print(f"After reinit:  phi range = [{phi.x.array.min():.3f}, {phi.x.array.max():.3f}]")
    
    # Assertions
    assert err_after < err_before, f"Reinitialization should reduce gradient error: {err_after} vs {err_before}"
    assert err_after < 0.2, f"Gradient error too large: {err_after}"
    
    # Check sign preservation (phi = -SDF convention)
    assert phi.x.array.max() > 0, "Should have positive values inside (material)"
    assert phi.x.array.min() < 0, "Should have negative values outside (void)"
    
    if MPI.COMM_WORLD.rank == 0:
        print("✓ Test passed: reinitialize_level_set preserves phi=-SDF convention")
    
    return phi_reinit, phi_initial


def test_reinitialize_level_set_beam():
    """
    Test reinitialize_level_set with a beam-like geometry (common in topology optimization).
    """
    if MPI.COMM_WORLD.rank == 0:
        print("\n" + "="*70)
        print("TEST 3: reinitialize_level_set with beam geometry")
        print("="*70)
    
    # Create rectangular mesh for beam
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD, 
        [[0.0, -0.12], [0.8, 0.12]], 
        [60, 18],
        mesh.CellType.triangle
    )
    V = fem.functionspace(msh, ("CG", 1))
    
    # Beam SDF: negative inside beam, positive outside
    def beam_sdf(x):
        x0, x1 = x[0], x[1]
        return np.maximum.reduce([
            x0 - 0.8,      # right boundary
            -x0,           # left boundary
            x1 - 0.12,     # top boundary
            -0.12 - x1,    # bottom boundary
        ])
    
    # Create phi = -SDF (positive inside beam)
    sdf = fem.Function(V)
    sdf.interpolate(beam_sdf)
    
    phi = fem.Function(V, name="phi")
    phi.x.array[:] = -sdf.x.array  # phi = -SDF
    
    # Add some smooth distortion to make it non-distance
    phi.x.array[:] = phi.x.array * (1.0 + 0.1 * np.sin(10 * phi.x.array))
    
    # Check before
    err_before = compute_grad_norm_L2(phi)
    if MPI.COMM_WORLD.rank == 0:
        print(f"Before reinit: L2 error of |grad phi| - 1 = {err_before:.6e}")
        print(f"Before reinit: phi range = [{phi.x.array.min():.3f}, {phi.x.array.max():.3f}]")
    
    # Reinitialize with automatic dtau
    phi_reinit = reinitialize_level_set(phi, nsteps=40, dtau=None)
    
    # Check after
    err_after = compute_grad_norm_L2(phi_reinit)
    if MPI.COMM_WORLD.rank == 0:
        print(f"After reinit:  L2 error of |grad phi| - 1 = {err_after:.6e}")
        print(f"After reinit:  phi range = [{phi.x.array.min():.3f}, {phi.x.array.max():.3f}]")
    
    # Assertions
    assert err_after < err_before, f"Reinitialization should reduce gradient error: {err_after} vs {err_before}"
    assert phi.x.array.max() > 0, "Should have positive values inside beam"
    assert phi.x.array.min() <= 0, "Should have non-positive values outside beam"
    
    if MPI.COMM_WORLD.rank == 0:
        print("✓ Test passed: reinitialize_level_set works for beam geometry")
    
    return phi_reinit


def visualize_reinitialization(output_dir="output_reinit_tests", circle_res=50, beam_res=(60, 18), sdf_steps=30, phi_steps=40):
    """
    Create visualization outputs for both reinitialization functions.
    """
    if MPI.COMM_WORLD.rank == 0:
        print("\n" + "="*70)
        print("VISUALIZATION: Creating output files")
        print("="*70)
    
    # Create output directory
    output_dir = Path(output_dir)
    if MPI.COMM_WORLD.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    MPI.COMM_WORLD.Barrier()
    
    # Test 1: Standard SDF visualization
    msh = mesh.create_unit_square(MPI.COMM_WORLD, circle_res, circle_res)
    V = fem.functionspace(msh, ("CG", 1))
    
    R = 0.3
    cx, cy = 0.5, 0.5
    
    # Initial distorted SDF
    def circle_sdf_distorted(x):
        dist = np.sqrt((x[0] - cx)**2 + (x[1] - cy)**2)
        sdf = dist - R
        return sdf * (1.0 + 0.2 * np.sin(5.0 * dist))
    
    sdf_init = fem.Function(V, name="sdf_initial")
    sdf_init.interpolate(circle_sdf_distorted)
    
    # Reinitialize
    sdf_final = fem.Function(V, name="sdf_reinit")
    sdf_final.x.array[:] = sdf_init.x.array.copy()
    sdf_final = reinitialize_sdf(sdf_final, nsteps=sdf_steps, dtau=None)
    
    # Compute gradient magnitude
    grad_init = fem.Function(V, name="grad_norm_initial")
    grad_final = fem.Function(V, name="grad_norm_reinit")
    
    grad_expr_init = ufl.sqrt(ufl.inner(ufl.grad(sdf_init), ufl.grad(sdf_init)))
    grad_expr_final = ufl.sqrt(ufl.inner(ufl.grad(sdf_final), ufl.grad(sdf_final)))
    
    grad_init.interpolate(fem.Expression(grad_expr_init, V.element.interpolation_points()))
    grad_final.interpolate(fem.Expression(grad_expr_final, V.element.interpolation_points()))
    
    # Write SDF test results
    sdf_path = output_dir / "test_sdf.xdmf"
    with io.XDMFFile(MPI.COMM_WORLD, str(sdf_path), "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(sdf_init, 0.0)
        xdmf.write_function(sdf_final, 1.0)
        xdmf.write_function(grad_init, 2.0)
        xdmf.write_function(grad_final, 3.0)
    
    # Test 2: phi = -SDF visualization
    def phi_distorted(x):
        dist = np.sqrt((x[0] - cx)**2 + (x[1] - cy)**2)
        sdf = dist - R
        phi = -sdf
        return phi * (1.0 + 0.2 * np.sin(5.0 * dist))
    
    phi_init = fem.Function(V, name="phi_initial")
    phi_init.interpolate(phi_distorted)
    
    phi_final = fem.Function(V, name="phi_reinit")
    phi_final.x.array[:] = phi_init.x.array.copy()
    phi_final = reinitialize_level_set(phi_final, nsteps=phi_steps, dtau=None)
    
    # Compute gradient magnitudes
    grad_phi_init = fem.Function(V, name="grad_phi_initial")
    grad_phi_final = fem.Function(V, name="grad_phi_reinit")
    
    grad_expr_phi_init = ufl.sqrt(ufl.inner(ufl.grad(phi_init), ufl.grad(phi_init)))
    grad_expr_phi_final = ufl.sqrt(ufl.inner(ufl.grad(phi_final), ufl.grad(phi_final)))
    
    grad_phi_init.interpolate(fem.Expression(grad_expr_phi_init, V.element.interpolation_points()))
    grad_phi_final.interpolate(fem.Expression(grad_expr_phi_final, V.element.interpolation_points()))
    
    # Write phi test results
    phi_path = output_dir / "test_phi.xdmf"
    with io.XDMFFile(MPI.COMM_WORLD, str(phi_path), "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(phi_init, 0.0)
        xdmf.write_function(phi_final, 1.0)
        xdmf.write_function(grad_phi_init, 2.0)
        xdmf.write_function(grad_phi_final, 3.0)
    
    if MPI.COMM_WORLD.rank == 0:
        print(f"✓ Visualization files created in '{output_dir}/' directory")
        print(f"  - test_sdf.xdmf: Standard SDF reinitialization")
        print(f"  - test_phi.xdmf: phi=-SDF reinitialization")
        print("\nOpen these files in ParaView to visualize:")
        print("  - Initial vs reinitialized fields")
        print("  - Gradient magnitude (should be ~1 after reinit)")
    
    return {
        "output_dir": output_dir,
        "sdf_file": sdf_path,
        "phi_file": phi_path,
    }


def test_visualization_outputs(tmp_path):
    """
    Smoke test that visualization artifacts are generated.
    """
    outdir = tmp_path / "reinit_viz"
    paths = visualize_reinitialization(
        output_dir=outdir,
        circle_res=12,
        beam_res=(12, 8),
        sdf_steps=10,
        phi_steps=12,
    )
    MPI.COMM_WORLD.Barrier()
    if MPI.COMM_WORLD.rank == 0:
        assert paths["sdf_file"].exists()
        assert paths["phi_file"].exists()


def run_all_tests():
    """
    Run all tests in sequence.
    """
    if MPI.COMM_WORLD.rank == 0:
        print("\n" + "="*70)
        print("RUNNING ALL REINITIALIZATION TESTS")
        print("="*70)
    
    try:
        # Run tests
        test_reinitialize_sdf_circle()
        test_reinitialize_level_set_circle()
        test_reinitialize_level_set_beam()
        visualize_reinitialization()
        
        if MPI.COMM_WORLD.rank == 0:
            print("\n" + "="*70)
            print("ALL TESTS PASSED ✓")
            print("="*70)
            print("\nSummary:")
            print("  1. reinitialize_sdf works correctly for standard SDF")
            print("  2. reinitialize_level_set handles phi=-SDF convention properly")
            print("  3. Both functions preserve sign and improve gradient quality")
            print("  4. Visualization files generated for inspection")
            print("\nKey takeaway:")
            print("  Use reinitialize_level_set() for phi in level_set.py optimization")
            print("  (since phi = -SDF with positive values inside material)")
            print("="*70 + "\n")
            
    except Exception as e:
        if MPI.COMM_WORLD.rank == 0:
            print(f"\n✗ Test failed with error: {e}")
            import traceback
            traceback.print_exc()
        raise


if __name__ == "__main__":
    run_all_tests()
