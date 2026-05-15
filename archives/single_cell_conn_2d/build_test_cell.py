from cellgen.cells.data import get_diamond_data_2d as _get_diamond_data_2d, get_rect_pivot_data_2d as _get_rect_pivot_data_2d
from cellgen.cells import StrutCell as _StrutCell
from cellgen.utils import Region as _Region

_region = _Region([0.0, 0.0], [1.0, 1.0], dim=2)

points, grid = _get_diamond_data_2d()
diamond_cell = _StrutCell(region=_region, points=points, grid=grid)

points, grid = _get_rect_pivot_data_2d()
pivot_cell = _StrutCell(region=_region, points=points, grid=grid)

__all__ = ["diamond_cell", "pivot_cell"]