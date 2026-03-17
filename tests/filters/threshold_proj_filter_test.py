"""
Test file for ThresholdProjectionFilter.

Tests the threshold heaviside function with numpy arrays and visualizes:
- Original/Blueprint (projection with theta=0)
- Dilated (projection with theta>0)
- Eroded (projection with theta<0)
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from cellgen.filters import ThresholdProjectionFilter, threshold_heaviside

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def test_basic_properties():
    """Test that the function satisfies basic mathematical properties."""
    print("=" * 60)
    print("Testing Basic Properties of Threshold Heaviside Function")
    print("=" * 60)

    eta = 0.3
    beta = 20.0

    # Test 1: f(eta) = eta (when theta=0)
    x_eta = np.array([eta])
    result_at_eta = threshold_heaviside(x_eta, eta, beta, theta=0.0)
    print(f"\nTest 1: f(eta) = eta")
    print(f"  eta = {eta}, f(eta) = {result_at_eta[0]:.10f}")
    assert np.abs(result_at_eta[0] - eta) < 1e-10, "Failed: f(eta) != eta"
    print("  ✓ PASSED")

    # Test 2: f(0) ≈ 0, f(1) ≈ 1
    x_bounds = np.array([0.0, 1.0])
    result_bounds = threshold_heaviside(x_bounds, eta, beta, theta=0.0)
    print(f"\nTest 2: Boundary conditions")
    print(f"  f(0) = {result_bounds[0]:.10f} (should be ≈ 0)")
    print(f"  f(1) = {result_bounds[1]:.10f} (should be ≈ 1)")
    assert result_bounds[0] < 0.01, "Failed: f(0) not close to 0"
    assert result_bounds[1] > 0.99, "Failed: f(1) not close to 1"
    print("  ✓ PASSED")

    # Test 3: Monotonicity
    x_test = np.linspace(0, 1, 1000)
    y_test = threshold_heaviside(x_test, eta, beta, theta=0.0)
    diff = np.diff(y_test)
    print(f"\nTest 3: Monotonicity check")
    print(f"  All derivatives >= 0: {np.all(diff >= -1e-10)}")
    assert np.all(diff >= -1e-10), "Failed: Not monotonic"
    print("  ✓ PASSED")

    # Test 4: Range preservation
    print(f"\nTest 4: Range preservation")
    print(f"  Output range: [{y_test.min():.6f}, {y_test.max():.6f}]")
    assert y_test.min() >= 0, f"Failed: Output < 0, {y_test.min()}"
    assert y_test.max() <= 1, f"Failed: Output > 1, {y_test.max()}"
    print("  ✓ PASSED")

    print("\n" + "=" * 60)
    print("All basic property tests PASSED!")
    print("=" * 60)


def test_morphological_operations():
    """Test dilation and erosion effects."""
    print("\n" + "=" * 60)
    print("Testing Morphological Operations (Dilation/Erosion)")
    print("=" * 60)

    eta = 0.5
    beta = 15.0
    delta = 0.02

    # Create a step function input
    x = np.linspace(0, 1, 500)
    input_step = np.where(x < 0.5, 0.1, 0.9)

    filter_obj = ThresholdProjectionFilter(beta=beta, eta=eta)
    x_proj, x_eroded, x_dilated = filter_obj.apply_with_offset(input_step, delta=delta)

    mid_idx = len(x) // 2
    print(f"\nComparing operations in transition region around x={x[mid_idx]:.3f}:")
    print(f"  Eroded:   {x_eroded[mid_idx]:.6f}")
    print(f"  Projected:{x_proj[mid_idx]:.6f}")
    print(f"  Dilated:  {x_dilated[mid_idx]:.6f}")

    assert np.all(x_dilated[mid_idx - 50:mid_idx + 50] >= x_eroded[mid_idx - 50:mid_idx + 50] - 1e-6), \
        "Dilation should be >= Erosion"

    print("\n  ✓ Morphological operations behave correctly")
    print("=" * 60)


def test_different_volume_fractions():
    """Test function behavior with different eta (volume fraction) values."""
    print("\n" + "=" * 60)
    print("Testing Different Volume Fractions (eta values)")
    print("=" * 60)

    x = np.linspace(0, 1, 500)
    beta = 20.0

    eta_values = [0.1, 0.3, 0.5, 0.7, 0.9]

    for eta in eta_values:
        y = threshold_heaviside(x, eta, beta, theta=0.0)
        idx = np.argmin(np.abs(x - eta))
        actual_at_eta = y[idx]
        error = abs(actual_at_eta - eta)

        print(f"  eta = {eta:.1f}: f(eta) = {actual_at_eta:.10f}, error = {error:.2e}")
        assert error < 5e-2, f"Failed for eta={eta}, error={error:.2e}"

    print("\n  ✓ All volume fractions tested successfully")
    print("=" * 60)


def plot_comprehensive_results():
    """
    Fixed 2x2 plot:
    - Correct intersection point at input(x) = eta, not x = eta
    - Cleaner input without excessive disturbance for clarity
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Parameters
    eta = 0.4
    beta = 10.0
    delta = 0.08

    # Generate 1D input data - SMOOTH transition without disturbance
    # This clearly shows the mapping from input density to projected density
    x = np.linspace(0, 1, 500)

    # Option 1: Pure smooth step (cleanest visualization of the mapping)
    input_smooth = 0.5 + 0.5 * np.tanh(10 * (x - 0.5))

    # Option 2: Slight disturbance (commented out - use if you want to test robustness)
    # input_smooth = input_smooth + 0.05 * np.sin(3 * np.pi * x)
    # input_smooth = np.clip(input_smooth, 0, 1)

    # Apply filter
    filter_obj = ThresholdProjectionFilter(beta=beta, eta=eta)
    x_proj, x_eroded, x_dilated = filter_obj.apply_with_offset(input_smooth, delta)

    # Find where input(x) = eta (the correct intersection point)
    idx_cross = np.argmin(np.abs(input_smooth - eta))
    x_cross = x[idx_cross]
    input_at_cross = input_smooth[idx_cross]
    proj_at_cross = x_proj[idx_cross]

    print(f"Intersection point: x={x_cross:.4f}, input(x)={input_at_cross:.4f}, f(input)={proj_at_cross:.4f}")

    # Plot 1: Input vs Output (the key plot showing the mapping)
    ax1 = axes[0, 0]

    # Plot input curve
    ax1.plot(x, input_smooth, 'k--', linewidth=2, label='Input ρ(x)', alpha=0.7)

    # Plot projected curves
    ax1.plot(x, x_proj, 'b-', linewidth=2.5, label='Projected (Blueprint)')
    ax1.plot(x, x_eroded, 'r-', linewidth=2, label='Eroded')
    ax1.plot(x, x_dilated, 'g-', linewidth=2, label='Dilated')

    # Mark the correct intersection point: where input(x) = eta
    # At this point, output = eta (by definition of the function)
    ax1.plot(x_cross, eta, 'ko', markersize=12, markerfacecolor='yellow',
             markeredgecolor='black', markeredgewidth=2, zorder=5,
             label=f'ρ(x) = η = {eta}')

    # Draw horizontal and vertical lines from intersection
    ax1.axhline(y=eta, color='gray', linestyle=':', alpha=0.5)
    ax1.axvline(x=x_cross, color='gray', linestyle=':', alpha=0.5)

    # Also mark where output = eta for each curve
    ax1.plot(x_cross, x_proj[idx_cross], 'b|', markersize=15, markeredgewidth=3)
    ax1.plot(x_cross, x_eroded[idx_cross], 'r|', markersize=15, markeredgewidth=3)
    ax1.plot(x_cross, x_dilated[idx_cross], 'g|', markersize=15, markeredgewidth=3)

    ax1.set_xlabel('x (Spatial Position)', fontsize=12)
    ax1.set_ylabel('Density', fontsize=12)
    ax1.set_title(f'1D Threshold Projection: η={eta}, β={beta}, δ={delta}',
                  fontsize=13, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)

    # Plot 2: Transfer function view (Input vs Output)
    ax2 = axes[0, 1]

    # Sort by input value to show the function mapping
    sort_idx = np.argsort(input_smooth)
    input_sorted = input_smooth[sort_idx]
    proj_sorted = x_proj[sort_idx]
    eroded_sorted = x_eroded[sort_idx]
    dilated_sorted = x_dilated[sort_idx]

    ax2.plot(input_sorted, proj_sorted, 'b-', linewidth=2.5, label='Projected (θ=0)')
    ax2.plot(input_sorted, eroded_sorted, 'r-', linewidth=2, label=f'Eroded (θ=-{delta})')
    ax2.plot(input_sorted, dilated_sorted, 'g-', linewidth=2, label=f'Dilated (θ=+{delta})')

    # Mark (eta, eta) point
    ax2.plot(eta, eta, 'ko', markersize=12, markerfacecolor='yellow',
             markeredgecolor='black', markeredgewidth=2, zorder=5,
             label=f'(η, η) = ({eta}, {eta})')
    ax2.axhline(y=eta, color='gray', linestyle=':', alpha=0.5)
    ax2.axvline(x=eta, color='gray', linestyle=':', alpha=0.5)

    # Add diagonal reference line
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1, label='Identity (y=x)')

    ax2.set_xlabel('Input Density ρ', fontsize=12)
    ax2.set_ylabel('Output Density F(ρ)', fontsize=12)
    ax2.set_title('Transfer Function: F(ρ) vs ρ', fontsize=13, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)

    # Plot 3: 2D example - Circular level-set field
    ax3 = axes[1, 0]

    nx, ny = 100, 100
    x2d = np.linspace(0, 1, nx)
    y2d = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(x2d, y2d)

    # Circular level-set
    center_x, center_y = 0.5, 0.5
    radius = 0.3
    distance = np.sqrt((X - center_x) ** 2 + (Y - center_y) ** 2)
    phi = distance - radius
    density_2d = 1.0 / (1.0 + np.exp(-beta * phi))

    # Apply threshold projection
    density_proj = threshold_heaviside(density_2d, eta, beta, theta=0.0)

    im = ax3.imshow(density_proj, extent=[0, 1, 0, 1], origin='lower',
                    cmap='RdYlBu_r', vmin=0, vmax=1)
    ax3.contour(X, Y, density_proj, levels=[eta], colors='black', linewidths=2)
    ax3.set_title(f'2D Projected Field (threshold contour at η={eta})',
                  fontsize=13, fontweight='bold')
    ax3.set_xlabel('x', fontsize=12)
    ax3.set_ylabel('y', fontsize=12)
    plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04, label='Projected Density')

    # Plot 4: Morphological gradient (Dilated - Eroded)
    ax4 = axes[1, 1]

    density_dilated = threshold_heaviside(density_2d, eta, beta, theta=delta)
    density_eroded = threshold_heaviside(density_2d, eta, beta, theta=-delta)
    morph_gradient = density_dilated - density_eroded

    im2 = ax4.imshow(morph_gradient, extent=[0, 1, 0, 1], origin='lower',
                     cmap='hot', vmin=0)
    ax4.contour(X, Y, density_proj, levels=[eta], colors='cyan', linewidths=2)
    ax4.set_title(f'Morphological Gradient (Dilated - Eroded)',
                  fontsize=13, fontweight='bold')
    ax4.set_xlabel('x', fontsize=12)
    ax4.set_ylabel('y', fontsize=12)
    plt.colorbar(im2, ax=ax4, fraction=0.046, pad=0.04, label='Gradient Magnitude')

    plt.tight_layout()
    plt.savefig('threshold_projection.png', dpi=150, bbox_inches='tight')
    print("\n✓ Fixed plot saved to 'threshold_projection.png'")
    plt.show()

    return fig, axes


def main():
    """Run all tests and generate plots."""
    print("\n" + "#" * 70)
    print("# Threshold Projection Filter Test Suite")
    print("#" * 70)

    # Run unit tests
    test_basic_properties()
    test_morphological_operations()
    test_different_volume_fractions()

    # Generate visualization
    print("\n" + "=" * 60)
    print("Generating Comprehensive Visualization")
    print("=" * 60)
    plot_comprehensive_results()

    print("\n" + "#" * 70)
    print("# All tests completed successfully!")
    print("#" * 70)


if __name__ == "__main__":
    main()