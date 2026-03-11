import time
import numpy as np
import matplotlib.pyplot as plt
from mpi4py import MPI
from dolfinx import mesh, fem, plot
import ufl
import os

from cellgen.filters.allen_cahn_filter import AllenCahnFilter

os.chdir(os.path.dirname(os.path.realpath(__file__)))

def create_noisy_levelset(V, h_min):
    """
    Creates a scalar field with:
    1. A main central circle (the desired structure).
    2. Jagged/Noisy boundaries on the main circle.
    3. Small floating islands (should be removed).
    """
    phi = fem.Function(V)

    # Get coordinates
    x = V.tabulate_dof_coordinates()
    # x[:,0] is X, x[:,1] is Y

    # 1. Main structure: Circle at (0.5, 0.5) with radius 0.25
    r = np.sqrt((x[:, 0] - 0.5) ** 2 + (x[:, 1] - 0.5) ** 2)
    base_shape = 0.25 - r

    # 2. Add high-frequency noise to the boundary (Jaggedness)
    # Frequency depends on angle
    theta = np.arctan2(x[:, 1] - 0.5, x[:, 0] - 0.5)
    noise = 0.02 * np.sin(20 * theta) * np.cos(10 * r)

    # 3. Add Floating Islands
    # Island 1: Small blob at (0.8, 0.8)
    r_island1 = np.sqrt((x[:, 0] - 0.8) ** 2 + (x[:, 1] - 0.8) ** 2)
    island1 = 0.04 - r_island1

    # Island 2: Tiny speck at (0.2, 0.2)
    r_island2 = np.sqrt((x[:, 0] - 0.2) ** 2 + (x[:, 1] - 0.2) ** 2)
    island2 = 0.025 - r_island2  # Very small, approx size of h_min

    # Combine signals: Max takes the union of shapes
    # We want a signed distance-like field, roughly -1 to 1
    values = base_shape + noise

    # Add islands (if island > values, it overwrites)
    values = np.maximum(values, island1)
    values = np.maximum(values, island2)

    # Scale to approx [-1, 1] for Allen Cahn
    # The filter clamps internally, but good practice to normalize roughly
    values = np.tanh(values * 10)

    phi.x.array[:] = values
    return phi


def calculate_perimeter(phi, V):
    """Estimate perimeter length of the 0-level set."""
    # Approximate perimeter using total variation of Heaviside
    grad_phi = ufl.grad(phi)
    # Smooth approximation of Dirac Delta
    eps = 0.02
    delta = (1 / np.pi) * (eps / (phi ** 2 + eps ** 2))
    perimeter_form = delta * ufl.sqrt(ufl.inner(grad_phi, grad_phi)) * ufl.dx
    return fem.assemble_scalar(fem.form(perimeter_form))


def test_all():
    # 1. Setup Mesh
    N = 40  # Resolution
    comm = MPI.COMM_WORLD
    msh = mesh.create_unit_square(comm, N, N)
    V = fem.functionspace(msh, ("CG", 1))
    h_min = 1.0 / N

    print(f"--- Test Configuration ---")
    print(f"Mesh: {N}x{N} elements")
    print(f"h_min: {h_min}")

    # 2. Create Initial Noisy State
    phi_noisy = create_noisy_levelset(V, h_min)

    # 3. Initialize Filter
    # Recommended settings: epsilon ~ 1.5*h to 3*h.
    # Larger epsilon = more aggressive island removal.
    epsilon_scale = 2.0
    ac_filter = AllenCahnFilter(
        V=V,
        h_min=h_min,
        epsilon_scale=epsilon_scale,
        mobility=5.0,
        dt=0.1,
        steps=2
    )

    print(f"\n--- Running Filter ---")
    print(f"Epsilon scale: {epsilon_scale}")

    # 4. Measure Speed
    start_time = time.perf_counter()
    phi_smooth = ac_filter.apply(phi_noisy)
    end_time = time.perf_counter()

    duration = end_time - start_time
    print(f"Execution Time: {duration:.4f} seconds")

    # 5. Analyze Results (Quantitative)
    # Check if values are within bounds
    min_val = np.min(phi_smooth.x.array)
    max_val = np.max(phi_smooth.x.array)
    print(f"Output Range: [{min_val:.3f}, {max_val:.3f}] (Should be close to [-1, 1])")

    # 6. Plotting
    try:
        # Extract data for plotting
        cells, types, x = plot.vtk_mesh(V)  # type: ignore
        # Simplified plotting using matplotlib for 2D scalar fields

        # We need to interpolate to a regular grid for simple matplotlib imshow
        # Or just use the raw arrays if we treat it as a point cloud
        points = V.tabulate_dof_coordinates()[:, :2]
        values_noisy = phi_noisy.x.array
        values_smooth = phi_smooth.x.array

        plt.figure(figsize=(12, 5))

        # Plot Noisy
        plt.subplot(1, 2, 1)
        plt.tricontourf(points[:, 0], points[:, 1], values_noisy, levels=20, cmap='coolwarm')
        plt.tricontour(points[:, 0], points[:, 1], values_noisy, levels=[0], colors='black', linewidths=2)
        plt.title("Before: Noisy with Islands")
        plt.axis('equal')

        # Plot Smooth
        plt.subplot(1, 2, 2)
        plt.tricontourf(points[:, 0], points[:, 1], values_smooth, levels=20, cmap='coolwarm')
        plt.tricontour(points[:, 0], points[:, 1], values_smooth, levels=[0], colors='black', linewidths=2)
        plt.title(f"After: Allen-Cahn Filter ({duration:.3f}s)")
        plt.axis('equal')

        filename = "test_allen_cahn_result.png"
        plt.savefig(filename)
        print(f"\nResult image saved to {filename}")
        plt.close()

    except Exception as e:
        print(f"Plotting skipped/failed: {e}")


if __name__ == "__main__":
    test_all()