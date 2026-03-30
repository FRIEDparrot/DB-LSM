from dolfinx import fem, mesh, io, plot
from mpi4py import MPI 
import ufl 
import numpy as np
import pyvista as pv
import os

from cellgen.sdf import (
    circle, reinitialize_sdf,
    compute_gradient_variance, reinitialize_level_set,
)
from cellgen.filters import HelmholtzFilter
from cellgen.benchmarks import initialize_cantilever_example
from cellgen.top import level_set_to_density
from cellgen.utils import min_mesh_size
from dolfinx.plot import vtk_mesh 

os.chdir(os.path.dirname(__file__))

def create_test_sdf():
    points = np.array([[0.0, 0.0], [1.0, 1.0]])
    msh = mesh.create_rectangle(MPI.COMM_WORLD, points, [20, 20])
    V = fem.functionspace(msh, ("P", 1))   # discontinuous galerkin space of order 0
    sdf = fem.Function(V)

    x = msh.geometry.x
    sdf_circ = circle(x, center=[0.5, 0.5], radius=0.3) 
    sdf.x.array[:] = sdf_circ
    # add the disturbance to the SDF inner and outer region 
    disturbance_outer = 0.1 * np.sin(15 * x[:, 0]) * np.sin(10 * x[:, 1]) * (sdf_circ > 0.12)
    disturbance_inner = 0.1 * np.sin(15 * x[:, 0]) * np.cos(10 * x[:, 1]) * (sdf_circ < -0.12)
    sdf.x.array[:] += disturbance_outer - disturbance_inner  
    return msh, sdf

def test_reinitialize_sdf():
    """Test the reinitialization of a signed distance function (SDF).
    The test creates a disturbed SDF for a circle, reinitializes it,
    and checks that the zero level set remains unchanged and that
    the gradient magnitude is close to 1.
    """
    save_path = "reinit_sdf.xdmf"
    msh, sdf = create_test_sdf()

    with io.XDMFFile(MPI.COMM_WORLD, save_path, "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(sdf, 0.0)

        # plot the function u
        topology, cell_types, geometry = vtk_mesh(msh)
        grid = pv.UnstructuredGrid(topology, cell_types, geometry)

        # reinitialize the SDF
        sdf_reinit = reinitialize_sdf(sdf)
        xdmf.write_function(sdf_reinit, 1.0) 
        
        # test if the level set on \phi=0 changed after reinitialization 
        # Check that no points changed sign (crossed the zero level set)
        sign_original = np.sign(sdf.x.array)
        sign_reinit = np.sign(sdf_reinit.x.array)
        sign_changed = np.sum(sign_original != sign_reinit)

        assert sign_changed/len(sign_original) < 0.01, f"Zero level set interface changed: {sign_changed} points changed sign after reinitialization"

        # Additionally verify that the gradient magnitude is close to 1 (signed distance property)
        grad_sdf = ufl.grad(sdf_reinit)
        grad_norm = ufl.sqrt(ufl.dot(grad_sdf, grad_sdf))
        
        # Project gradient norm to DG0 space for evaluation
        DG0 = fem.functionspace(msh, ("DG", 0))
        grad_norm_proj = fem.Function(DG0)
        grad_norm_expr = fem.Expression(grad_norm, DG0.element.interpolation_points)
        grad_norm_proj.interpolate(grad_norm_expr)
        
        # Check gradient magnitude is close to 1 (within reasonable tolerance)
        grad_deviation = np.abs(grad_norm_proj.x.array - 1.0).max()
        assert grad_deviation < 0.4, f"Gradient magnitude deviates too much from 1: max deviation = {grad_deviation}"

def test_helmholtz_filter_smoothing():
    """Test the Helmholtz filter smoothing functionality.
    
    The test verifies:
    1. The filter reduces high-frequency oscillations
    2. The zero level set position changes are bounded
    3. The filtered SDF maintains monotonicity properties
    4. The smoothing strength increases with alpha parameter
    """
    save_path = "helmholtz_filter_test.xdmf"
    msh, sdf = create_test_sdf()
    hmin = min_mesh_size(msh)
    
    # Test with different alpha values
    alphas = np.arange(0.1, 2.0, 0.1)  # alpha from 1 to 5

    with io.XDMFFile(MPI.COMM_WORLD, save_path, "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(sdf, 0.0)
        smoothness_metrics = []
        
        for i, alpha in enumerate(alphas):
            helmholtz = HelmholtzFilter(V=sdf.function_space, bcs=[], h_min=hmin, alpha=alpha)
            sdf_filtered = helmholtz.apply(sdf)
            xdmf.write_function(sdf_filtered, float(i + 1))
            
            # Test 1: Check that smoothing reduces variance in gradient
            grad_original = compute_gradient_variance(sdf)
            grad_filtered = compute_gradient_variance(sdf_filtered)
            
            # Filtered should have lower gradient variance (smoother)
            assert grad_filtered <= grad_original, \
                f"Filter with alpha={alpha} did not reduce gradient variance"
            
            smoothness_metrics.append(grad_filtered)
            
            # Test 2: Check that most points don't change sign drastically
            # (zero level set should move but not disappear)
            sign_original = np.sign(sdf.x.array)
            sign_filtered = np.sign(sdf_filtered.x.array)
            sign_changed_ratio = np.sum(sign_original != sign_filtered) / len(sign_original)
            
            # Allow some sign changes near zero level set, but not too many
            assert sign_changed_ratio < 0.5, \
                f"Too many points changed sign ({sign_changed_ratio*100:.1f}%)"
            print(f"Alpha={alpha}: Sign changed ratio = {sign_changed_ratio*100:.2f}%")
            
            # Test 3: Check that zero level set displacement is reasonable
            # Find points near zero level set
            near_zero = np.abs(sdf.x.array) < 0.1
            if np.any(near_zero):
                displacement = np.abs(sdf_filtered.x.array[near_zero] - sdf.x.array[near_zero])
                max_displacement = np.max(displacement)
                
                # Displacement should be bounded (shape preserved approximately)
                assert max_displacement < 0.2, \
                    f"Zero level set displaced too much: {max_displacement}"
        
        # Test 4: Verify that larger alpha leads to smoother results
        for i in range(len(smoothness_metrics) - 1):
            assert smoothness_metrics[i] >= smoothness_metrics[i+1], \
                f"Larger alpha should produce smoother results"
        
        print("All Helmholtz filter works passed!")
        print(f"Gradient variances for alphas {alphas}: {smoothness_metrics}")

def test_helmholtz_filter_with_reinit():
    """Test combining Helmholtz filtering with SDF reinitialization.
    
    Typical workflow: smooth with Helmholtz -> reinitialize to restore SDF properties
    """
    save_path = "helmholtz_with_reinit.xdmf"
    msh, sdf = create_test_sdf()
    hmin = min_mesh_size(msh)
    
    with io.XDMFFile(MPI.COMM_WORLD, save_path, "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(sdf, 0.0)
        
        # Apply Helmholtz filter
        helmholtz = HelmholtzFilter(V=sdf.function_space, bcs=[], h_min= hmin, alpha=2.0)
        sdf_filtered = helmholtz.apply(sdf)
        xdmf.write_function(sdf_filtered, 1.0)
        
        # Reinitialize to restore SDF properties
        sdf_reinit = reinitialize_sdf(sdf_filtered)
        xdmf.write_function(sdf_reinit, 2.0)
        
        # Check that reinitialized SDF has unit gradient
        grad_sdf = ufl.grad(sdf_reinit)
        grad_norm = ufl.sqrt(ufl.dot(grad_sdf, grad_sdf))
        
        DG0 = fem.functionspace(msh, ("DG", 0))
        grad_norm_proj = fem.Function(DG0)
        grad_norm_expr = fem.Expression(grad_norm, DG0.element.interpolation_points)
        grad_norm_proj.interpolate(grad_norm_expr)
        
        grad_deviation = np.abs(grad_norm_proj.x.array - 1.0).max()
        assert grad_deviation < 0.4, \
            f"After filtering and reinit, gradient deviates too much: {grad_deviation}"
        
        print("Helmholtz + reinitialization test passed!")

def test_reinitialize_on_element():
    mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example()
    V0 = fem.functionspace(msh, ("DG", 0))
    rho, _, _ = level_set_to_density(phi0, V_rho=V0, vol_frac=0.4)

    rho_reinit = reinitialize_level_set(rho - 0.4)
    plot.vtk_mesh(msh, rho_reinit, "rho_reinit", "DG", 0, save_path="reinit_on_element.pvd")
    plotter = pv.Plotter()
    plotter.add_mesh(pv.UnstructuredGrid(*vtk_mesh(msh)), scalars=rho_reinit.x.array, cmap="viridis")
    plotter.show()


if __name__ == "__main__":
    test_reinitialize_sdf()
    test_helmholtz_filter_smoothing()
    test_helmholtz_filter_with_reinit()
    test_reinitialize_on_element()