from basix import CellType, make_quadrature


def elem_gaussian_points(cell_type: CellType, degree: int):
    """Return the Gaussian quadrature points for a given cell type and degree."""
    # Get the quadrature points and weights
    points, weights = make_quadrature(cell_type, degree)
    return points
