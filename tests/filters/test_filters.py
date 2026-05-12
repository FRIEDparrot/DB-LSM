import numpy as np
import pytest
from mpi4py import MPI
from dolfinx import mesh, fem
from scipy.special import comb
from scipy.sparse import csr_matrix
import sys

from cellgen.filters.distance_filters import DistanceBasedFilter, BinomialSensitivityFilter
from cellgen.utils import element_centroids, element_volumes

def _manual_binomial(sensitivities: np.ndarray, nelx: int, nely: int, order: int) -> np.ndarray:
    kernel_1d = np.array([comb(2 * order, i, exact=True) for i in range(2 * order + 1)], dtype=float)
    kernel_2d = np.outer(kernel_1d, kernel_1d) / np.sum(kernel_1d) ** 2

    grid = sensitivities.reshape((nelx, nely))
    output = np.zeros_like(grid, dtype=float)

    for ix in range(nelx):
        for iy in range(nely):
            acc = 0.0
            for kx in range(-order, order + 1):
                for ky in range(-order, order + 1):
                    nx = ix + kx
                    ny = iy + ky
                    if 0 <= nx < nelx and 0 <= ny < nely:
                        acc += kernel_2d[kx + order, ky + order] * grid[nx, ny]
            output[ix, iy] = acc

    return output.ravel()


def test_element_sensitivity_filter_weights_and_application():
    domain = mesh.create_unit_interval(MPI.COMM_SELF, 3)
    radius = 0.5
    sensitivity = np.array([1.0, 2.0, 4.0])

    filt = DistanceBasedFilter(domain, rmin=radius, p=2.0)
    filtered = filt.apply(sensitivity)

    centroids = np.linspace(1.0 / 6.0, 5.0 / 6.0, 3)
    volumes = filt.volumes

    expected = []
    for i in range(len(centroids)):
        distances = np.abs(centroids - centroids[i])
        mask = distances <= radius
        weights = np.maximum(0.0, (radius - distances[mask]) ** 2) * volumes[mask]
        expected.append(np.sum(weights * sensitivity[mask]) / (np.sum(weights) + 1e-16))
    expected = np.array(expected)

    row_sums = np.asarray(filt.H.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, np.ones_like(row_sums))
    np.testing.assert_allclose(filtered, expected)


def _build_distance_filter_matrix_reference(
    points: np.ndarray,
    filter_radius: float,
    p: float,
    volumes: np.ndarray | None = None,
) -> csr_matrix:
    """Reference O(n^2) distance-filter builder (legacy algorithm)."""
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    row_idx, col_idx, weights = [], [], []

    for i in range(n):
        distances = np.linalg.norm(points - points[i], axis=1)
        neighbors = np.where(distances <= filter_radius)[0]
        w = np.maximum(0.0, ((filter_radius - distances[neighbors]) / filter_radius) ** p)
        if volumes is not None:
            w = w * volumes[neighbors]
        w = w / (np.sum(w) + 1e-16)

        row_idx.extend([i] * len(neighbors))
        col_idx.extend(neighbors.tolist())
        weights.extend(w.tolist())

    return csr_matrix((weights, (row_idx, col_idx)), shape=(n, n))


@pytest.mark.parametrize(
    "msh",
    [
        mesh.create_rectangle(
            MPI.COMM_SELF,
            np.array([[0.0, 0.0], [1.0, 1.0]]),
            [10, 10],
            cell_type=mesh.CellType.quadrilateral,
        ),
        mesh.create_box(
            MPI.COMM_SELF,
            np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
            [5, 5, 5],
            cell_type=mesh.CellType.hexahedron,
        ),
    ],
)
def test_element_filter_matrix_close_to_reference(msh):
    radius = 0.3
    p = 1.2
    filt = DistanceBasedFilter(msh, rmin=radius, p=p, filter_type="element")

    points = element_centroids(msh)
    volumes = element_volumes(msh)
    H_ref = _build_distance_filter_matrix_reference(points, radius, p, volumes=volumes)

    np.testing.assert_allclose(filt.H.toarray(), H_ref.toarray(), rtol=1e-12, atol=1e-12)

    row_sum_new = np.asarray(filt.H.sum(axis=1)).ravel()
    row_sum_ref = np.asarray(H_ref.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sum_new, np.ones_like(row_sum_new), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(row_sum_ref, np.ones_like(row_sum_ref), rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    sys.exit(pytest.main(sys.argv))
