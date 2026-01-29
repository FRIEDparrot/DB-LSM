import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI
from dolfinx import mesh

from cellgen.utils.util_functions import (
    element_centroids, 
    element_volumes, 
    min_mesh_size
)

def test_element_volumes_unit_square_triangles():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1, cell_type=mesh.CellType.triangle)

    volumes = element_volumes(domain)

    ncells = domain.topology.index_map(domain.topology.dim).size_local
    expected = np.full(ncells, 0.5)
    np.testing.assert_allclose(volumes, expected)


def test_element_centroids_unit_square_triangles():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1, cell_type=mesh.CellType.triangle)

    centroids = element_centroids(domain)

    expected = np.array([[2 / 3, 1 / 3, 0.0], [1 / 3, 2 / 3, 0.0]])
    np.testing.assert_allclose(
        np.array(sorted(centroids.tolist())),
        np.array(sorted(expected.tolist())),
    )

def test_min_mesh_size():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 4, 4, cell_type=mesh.CellType.triangle)

    h_min = min_mesh_size(domain) 
    expected_h_min = 0.25 * np.sqrt(2)  # minimum diameter of triangles in a 4x4 unit square mesh
    np.testing.assert_allclose(h_min, expected_h_min)

if __name__ == "__main__":
    test_element_volumes_unit_square_triangles()
    test_element_centroids_unit_square_triangles()
    test_min_mesh_size()