import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI
from dolfinx import mesh

from cellgen.utils.util_functions import element_centroids, element_volumes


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

if __name__ == "__main__":
    test_element_volumes_unit_square_triangles()
    test_element_centroids_unit_square_triangles()
