import os

from cellgen.cells import StrutCell
from cellgen.cells.data import get_face_center_strut_data_2d, get_cell_strut_data_2d
from cellgen.problems import SIMPOptimProblemConfig
from cellgen.utils import Region
from demos.cell_conn.cell_conn_SIMP import CellConnSIMPProblem

os.chdir(os.path.dirname(os.path.realpath(__file__)))


def build_custom_cell_pair() -> tuple[StrutCell, StrutCell]:
    r"""
    Build a non-default left/right cell pair for dataset generation.
    """
    cell_region = Region([0.0, 0.0], [1.0, 1.0], dim=2)

    points_left, grid_left = get_cell_strut_data_2d(t=0.25)  # square-like cell with pivot points
    points_right, grid_right = get_face_center_strut_data_2d()

    cell_left = StrutCell(region=cell_region, points=points_left, grid=grid_left)
    cell_right = StrutCell(region=cell_region, points=points_right, grid=grid_right)
    return cell_left, cell_right


def test_custom_cell_pair() -> None:
    r"""
    Lightweight test for custom cell construction.

    This only verifies geometry payload shape and does not run optimization.
    """
    cell_left, cell_right = build_custom_cell_pair()
    assert cell_left.points.shape[1] == 2, "Left cell points must be 2D."
    assert cell_right.points.shape[1] == 2, "Right cell points must be 2D."
    assert cell_left.grid.shape[1] == 2, "Left cell grid must store edge pairs."
    assert cell_right.grid.shape[1] == 2, "Right cell grid must store edge pairs."
    print("Custom cell pair test passed: square (left) + face-center (right).")


if __name__ == "__main__":
    cfg = SIMPOptimProblemConfig(
        vol_frac=0.3,
        max_iterations=50,
        result_dir="cell_dataset_results_square_face",
        result_filename="cell_dataset_square_face.xdmf",
        history_filename="cell_dataset_square_face_history.csv",
        store_density_results=True,
        density_results_filename="cell_dataset_square_face_density.npy",
        penalty=3.0,
        filter_radius=3.0,
        backend="oc",
    )

    left_cell, right_cell = build_custom_cell_pair()
    test_custom_cell_pair()
    problem = CellConnSIMPProblem(config=cfg, cell_left=left_cell, cell_right=right_cell)
    print("Begin cell dataset generation (SIMP, custom cells)")
    problem.solve()
    print("End cell dataset generation")
