import numpy as np
import pytest
from mpi4py import MPI
from dolfinx import mesh, fem
from scipy.special import comb
import pathlib
import sys

from cellgen.top.filters import ElementSensitivityFilter, BinomialSensitivityFilter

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

    filt = ElementSensitivityFilter(domain, filter_radius=radius)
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


def test_binomial_filter_matches_manual_convolution():
    nelx = nely = 3
    order = 1
    sensitivity = np.arange(1, 10, dtype=float)

    filt = BinomialSensitivityFilter(None, nelx, nely, filter_order=order)
    filtered = filt.apply(sensitivity)
    expected = _manual_binomial(sensitivity, nelx, nely, order)

    np.testing.assert_allclose(filtered, expected)
    assert filtered[4] == pytest.approx(5.0)


def test_element_filter_apply_to_function_returns_projected_function():
    domain = mesh.create_unit_interval(MPI.COMM_SELF, 3)
    V = fem.functionspace(domain, ("CG", 1))
    beta_expr = fem.Function(V)
    beta_expr.interpolate(lambda x: 1.0 + x[0])

    filt = ElementSensitivityFilter(domain, filter_radius=0.5)
    filtered = filt.apply_to_function(beta_expr)

    assert isinstance(filtered, fem.Function)
    assert filtered.function_space.mesh is V.mesh
    assert filtered.function_space.ufl_element() == V.ufl_element()
    assert filtered.x.array.shape == beta_expr.x.array.shape
    assert np.isfinite(filtered.x.array).all()

if __name__ == "__main__":
    sys.exit(pytest.main(sys.argv))