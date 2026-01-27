import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI
from dolfinx import mesh

from cellgen.utils.util_functions import element_volumes


def test_element_volumes_unit_square_triangles():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1, cell_type=mesh.CellType.triangle)

    volumes = element_volumes(domain)

    ncells = domain.topology.index_map(domain.topology.dim).size_local
    expected = np.full(ncells, 0.5)
    np.testing.assert_allclose(volumes, expected)

if __name__ == "__main__":
    test_element_volumes_unit_square_triangles()