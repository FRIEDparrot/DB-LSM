import sys
import time
from pathlib import Path

import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem
from dolfinx.fem import assemble_vector
from cellgen.utils.msc import (
    element_centroids, 
    element_volumes, 
    min_mesh_size,
    nodal_volumes
)

def test_element_volumes_unit_square_triangles():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1, cell_type=mesh.CellType.triangle)

    volumes = element_volumes(domain)

    n_cells = domain.topology.index_map(domain.topology.dim).size_local
    expected = np.full(n_cells, 0.5)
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

def test_nodal_volumes():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 4, 4, cell_type=mesh.CellType.triangle)

    t1 = time.time()
    nodal_vols = nodal_volumes(domain)
    t1_cost = time.time() - t1
    print(nodal_vols, "time cost: ", t1_cost)

    assert np.isclose(np.sum(nodal_vols), 1.0, atol=1e-3), "Sum of nodal volumes should equal total volume of the domain (1.0 for unit square)"

if __name__ == "__main__":
    test_element_volumes_unit_square_triangles()
    test_element_centroids_unit_square_triangles()
    test_min_mesh_size()
    test_nodal_volumes()