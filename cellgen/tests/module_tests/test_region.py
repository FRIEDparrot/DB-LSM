"""Tests for Region utilities."""
import numpy as np

from cellgen.utils.region import Region, transform_region_points


def test_region_from_diagonal_points_3d():
    domain = Region([0, 1, 2], [3, 4, 5])
    assert domain.to_tuple() == (0, 1, 2, 3, 4, 5)
    np.testing.assert_array_equal(domain.corners[0], np.array([0, 1, 2]))
    np.testing.assert_array_equal(domain.corners[1], np.array([3, 4, 5]))


def test_region_from_diagonal_points_2d():
    domain = Region([0, 0], [2, 3], dim=2)
    assert domain.to_tuple() == (0, 0, 2, 3)
    np.testing.assert_array_equal(domain.corners[0], np.array([0, 0]))
    np.testing.assert_array_equal(domain.corners[1], np.array([2, 3]))


def test_transform_domain_points_with_diagonal_regions():
    domain1 = Region([1, 2, 3], [4, 5, 6])
    domain2 = Region([1, 2, 3], [7, 8, 9])
    points = np.array([2, 3, 4])

    new_coords = transform_region_points(points, region1=domain1, region2=domain2)

    np.testing.assert_array_equal(new_coords, np.array([[3, 4, 5]]))
