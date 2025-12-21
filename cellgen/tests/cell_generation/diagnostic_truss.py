"""Quick diagnostic to check TRUSS generation"""
from cellgen.generator.cell_generation import LatticeGenerator

print("Testing TRUSS generation with SDF fix...")

gen = LatticeGenerator(resolution=20)
F, (x, y, z) = gen.generateTRUSS(num_types=1, seed=42)

print(f"\nField statistics:")
print(f"  Shape: {F.shape}")
print(f"  Min: {F.min():.6f}")
print(f"  Max: {F.max():.6f}")
print(f"  Mean: {F.mean():.6f}")
print(f"  Negative values (inside): {(F < 0).sum()} / {F.size}")
print(f"  Zero values: {(F == 0).sum()}")
print(f"  Positive values (outside): {(F > 0).sum()} / {F.size}")

# Check if we have a valid interior
if (F < 0).sum() > 0:
    print("\n✓ Field has negative interior (correct SDF)")
else:
    print("\n✗ WARNING: No negative values - structure might be empty")

# Check threshold value
threshold_check = (F <= 0).sum()
print(f"\nPoints at or below threshold (0): {threshold_check}")

print("\nTest complete!")

