"""Test LatticeGenerator and TPMS generation"""
from cellgen.cells import LatticeGenerator
from cellgen.utils.domain import Domain

print("=== Testing LatticeGenerator ===")

# Test 1: Default domain
print("\n1. Create generator with default domain:")
gen1 = LatticeGenerator(resolution=10)
print(f"   Domain: {gen1.domain}")
print(f"   Resolution: {gen1.resolution}")

# Test 2: Custom domain as tuple
print("\n2. Create generator with custom domain (tuple):")
gen2 = LatticeGenerator(domain=(0, 0, 0, 2, 2, 2), resolution=10)
print(f"   Domain: {gen2.domain}")

# Test 3: Custom domain as Domain object
print("\n3. Create generator with Domain object:")
custom_domain = Domain([0, 1], [0, 1], [0, 1])
gen3 = LatticeGenerator(domain=custom_domain, resolution=10)
print(f"   Domain: {gen3.domain}")

# Test 4: Generate TPMS - Schwarz P
print("\n4. Generate Schwarz P surface:")
F_P, (x, y, z) = gen1.generateTPMS(alpha=(1.0, 0.0, 0.0), t=(0., 0., 0.))
print(f"   Field shape: {F_P.shape}")
print(f"   Field range: [{F_P.min():.3f}, {F_P.max():.3f}]")
print(f"   Coordinates shape: x={len(x)}, y={len(y)}, z={len(z)}")

# Test 5: Generate TPMS - Schwarz D
print("\n5. Generate Schwarz D surface:")
F_D, _ = gen1.generateTPMS(alpha=(0.0, 1.0, 0.0), t=(0., 0., 0.))
print(f"   Field shape: {F_D.shape}")
print(f"   Field range: [{F_D.min():.3f}, {F_D.max():.3f}]")

# Test 6: Generate TPMS - Schoen F-RD
print("\n6. Generate Schoen F-RD surface:")
F_FRD, _ = gen1.generateTPMS(alpha=(0.0, 0.0, 1.0), t=(0., 0., 0.))
print(f"   Field shape: {F_FRD.shape}")
print(f"   Field range: [{F_FRD.min():.3f}, {F_FRD.max():.3f}]")

# Test 7: Generate mixed TPMS
print("\n7. Generate mixed TPMS:")
alpha = (0.5, 0.3, 0.2)
t = (0.1, -0.1, 0.0)
F_mixed, _ = gen1.generateTPMS(alpha=alpha, t=t)
print(f"   Alpha: {alpha}")
print(f"   Threshold: {t}")
print(f"   Field shape: {F_mixed.shape}")
print(f"   Field range: [{F_mixed.min():.3f}, {F_mixed.max():.3f}]")

# Test 8: Test strut field calculation
print("\n8. Test strut field calculation:")
endpoints = [0, 0, 0, 1, 1, 1]  # diagonal strut
diameter = 0.2
phi = gen1._calculate_strut_field(endpoints, diameter)
print(f"   Strut field shape: {phi.shape}")
print(f"   Strut field range: [{phi.min():.3f}, {phi.max():.3f}]")

print("\n=== All tests passed! ===")

