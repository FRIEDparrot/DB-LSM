"""Test TRUSS generation functionality"""
from cellgen.generator.cell_generation import LatticeGenerator
from cellgen.plot.plotter import ImplicitPlotter
from cellgen.utils.domain import Domain

print("=== Testing TRUSS Generation ===\n")

# Test 1: Generate random truss with default settings
print("1. Generate random TRUSS (default settings):")
gen1 = LatticeGenerator(resolution=40)
F1, (x, y, z) = gen1.generateTRUSS(seed=42)
print(f"   Field shape: {F1.shape}")
print(f"   Field range: [{F1.min():.3f}, {F1.max():.3f}]\n")

# Test 2: Generate truss with specific number of types
print("2. Generate TRUSS with 2 lattice types:")
gen2 = LatticeGenerator(resolution=40)
F2, _ = gen2.generateTRUSS(num_types=2, seed=123)
print(f"   Field shape: {F2.shape}")
print(f"   Field range: [{F2.min():.3f}, {F2.max():.3f}]\n")

# Test 3: Generate truss with custom diameters
print("3. Generate TRUSS with custom diameters:")
custom_diameters = {
    'cube': 0.15,
    'octahedron': 0.25,
    'octet_truss': 0.1,
}
gen3 = LatticeGenerator(resolution=40)
F3, _ = gen3.generateTRUSS(num_types=3, diameters=custom_diameters, seed=456)
print(f"   Field shape: {F3.shape}")
print(f"   Field range: [{F3.min():.3f}, {F3.max():.3f}]\n")

# Test 4: Generate single lattice type
print("4. Generate TRUSS with single lattice type:")
gen4 = LatticeGenerator(resolution=40)
F4, _ = gen4.generateTRUSS(num_types=1, seed=789)
print(f"   Field shape: {F4.shape}")
print(f"   Field range: [{F4.min():.3f}, {F4.max():.3f}]\n")

# Test 5: Generate with custom domain
print("5. Generate TRUSS with custom domain:")
custom_domain = Domain((0, 0, 0, 2, 2, 2))
gen5 = LatticeGenerator(domain=custom_domain, resolution=40)
F5, _ = gen5.generateTRUSS(num_types=3, seed=321)
print(f"   Domain: {gen5.domain}")
print(f"   Field shape: {F5.shape}")
print(f"   Field range: [{F5.min():.3f}, {F5.max():.3f}]\n")

print("=== All tests passed! ===\n")

# Visualize one example
print("Visualizing TRUSS example...")
print("(Close the window to continue)")
plotter = ImplicitPlotter(resolution=40)
plotter.plot(F1, name='Mixed_TRUSS', smooth_iter=15)

print("\nDemo complete!")

