"""
Test script for refactored mesh_sdf.py using gmsh
"""
import sys
sys.path.insert(0, '.')

from cellgen.implicit.mesh_sdf import load_mesh_from_file, compute_sdf_by_mesh
import numpy as np

# Test loading mesh from .msh file
mesh_file = "cellgen/tests/schwarzP_lattice.msh"

print("Loading mesh using gmsh...")
mesh, info = load_mesh_from_file(mesh_file)

print("\n=== Mesh Information ===")
print(f"Vertices: {info['num_vertices']}")
print(f"Faces: {info['num_faces']}")
print(f"Boundary entities: {info['num_boundary_entities']}")
print(f"Is watertight: {info['is_watertight']}")
print(f"Volume: {info['volume']}")
print(f"Bounds: {info['bounds']}")

print("\n=== Computing SDF ===")
sdf_volume, sdf_info = compute_sdf_by_mesh(mesh, resolution=32, padding=0.01)

print(f"SDF shape: {sdf_volume.shape}")
print(f"SDF min: {sdf_volume.min():.4f}")
print(f"SDF max: {sdf_volume.max():.4f}")
print(f"Method: {sdf_info['method']}")
print(f"Surface samples: {sdf_info['surface_samples']}")

print("\n✓ Test completed successfully!")
