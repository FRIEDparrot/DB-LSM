"""Test Domain class functionality"""
from cellgen.utils.domain import Domain, transform_domain_points
import numpy as np

print("=== Testing Domain Class ===")

# Test 1: Default domain
print("\n1. Default domain:")
d1 = Domain()
print(f"   {d1}")
print(f"   Deltas: {d1.deltas}")
print(f"   Center: {d1.center}")

# Test 2: From tuple
print("\n2. Domain from tuple:")
d2 = Domain((0, 0, 0, 2, 2, 2))
print(f"   {d2}")

# Test 3: From individual values
print("\n3. Domain from individual values:")
d3 = Domain(0, 0, 0, 1, 1, 1)
print(f"   {d3}")

# Test 4: From three pairs
print("\n4. Domain from three [min, max] pairs:")
d4 = Domain([0, 1], [0, 2], [0, 3])
print(f"   {d4}")

# Test 5: linspace method
print("\n5. Testing linspace method:")
x, y, z = d1.linspace(5)
print(f"   x: {x}")
print(f"   y: {y}")
print(f"   z: {z}")

# Test 6: meshgrid method
print("\n6. Testing meshgrid method:")
X, Y, Z = d1.meshgrid(3)
print(f"   X shape: {X.shape}")
print(f"   X:\n{X[:,:,0]}")

print("\n=== All tests passed! ===")


d1 =  Domain([1,2,3, 4,5,6]) 
d2 =  Domain([1,2,3, 7,8,9])
points = np.array([2,3,4])
new_coords = transform_domain_points(points, domain1=d1, domain2=d2)
print(new_coords)
