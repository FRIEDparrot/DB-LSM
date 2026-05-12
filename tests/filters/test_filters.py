import numpy as np
import pytest
from mpi4py import MPI
from dolfinx import mesh, fem
from scipy.special import comb
import sys

from cellgen.filters.distance_filters import DistanceBasedFilter, BinomialSensitivityFilter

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



if __name__ == "__main__":
    sys.exit(pytest.main(sys.argv))