"""Test that plotting works without opening GUI"""
from cellgen.generator.cell_generation import LatticeGenerator
from cellgen.plot.plotter import ImplicitPlotter
import pyvista as pv

print("Testing TRUSS plotting with fixed threshold...")

# Set PyVista to off-screen mode to avoid GUI
pv.OFF_SCREEN = True

gen = LatticeGenerator(resolution=30)
F, coords = gen.generateTRUSS(num_types=1, seed=42)

print(f"\nField statistics:")
print(f"  Shape: {F.shape}")
print(f"  Min: {F.min():.6f}")
print(f"  Max: {F.max():.6f}")
print(f"  Negative (inside): {(F < 0).sum()}")
print(f"  Positive (outside): {(F > 0).sum()}")

# Test the plotter without showing
plotter_obj = ImplicitPlotter(resolution=30)
grid = plotter_obj.create_grid()
grid.point_data['test'] = F.flatten(order='F')

print(f"\nGrid info:")
print(f"  Grid points: {grid.n_points}")
print(f"  Grid cells: {grid.n_cells}")

# Test threshold operation
solid = grid.threshold(value=0.0, scalars='test', invert=True)
print(f"\nThreshold result (invert=True, keeps <= 0):")
print(f"  Solid points: {solid.n_points}")
print(f"  Solid cells: {solid.n_cells}")

if solid.n_points > 0:
    surface = solid.extract_surface()
    print(f"\nSurface extraction:")
    print(f"  Surface points: {surface.n_points}")
    print(f"  Surface cells: {surface.n_cells}")

    if surface.n_points > 0:
        print("\n✓ SUCCESS: TRUSS can be plotted!")
    else:
        print("\n✗ FAILURE: Surface has no points")
else:
    print("\n✗ FAILURE: Threshold produced empty mesh")

print("\nTest complete!")

