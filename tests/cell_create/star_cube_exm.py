import numpy as np
import os 
from cellgen.cells.data import get_star_cube_data
from cellgen.cells.data.strut_data_2d import get_face_center_strut_data_2d
from cellgen.cells import StrutCell 
from cellgen.utils import Region 

os.chdir(os.path.dirname(__file__))

def test_2d_strut_cell_creation():
    define_region = Region([0, 0], [1, 1], dim=2)
    points_2d, grid_2d = get_face_center_strut_data_2d()
    cell_2d = StrutCell(define_region, points_2d, grid_2d)

    path, meta = cell_2d.create_strut(
        define_region,
        mesh_size=0.02, 
        file_name="../models/test_2d_strut_cell.msh")
    
    print(f"2D strut cell created: {path}") 


def test_2d_mesh_cell_creation():
    define_region = Region([0, 0], [1, 1], dim=2)
    points_2d, grid_2d = get_face_center_strut_data_2d()
    cell_2d = StrutCell(define_region, points_2d, grid_2d)

    path, meta = cell_2d.create(
        region=define_region,
        diameters=0.1,
        mesh_size=0.02,
        file_name="../models/test_2d_cell.msh",
        add_vertex=True
    )

    print(f"2D strut cell created: {path}")

def test_3d_strut_cell_creation():
    points, grid = get_star_cube_data()
    define_region = Region([0,0,0], [1, 1, 1], dim=3)
    cell1 = StrutCell(define_region, points, grid)
    path, meta = cell1.create_strut(
        define_region,
        mesh_size=0.05,  
        file_name="../models/star_cube_strut.msh"
    )
    print(f"Star cube strut cell created: {path}")
    

def test_3d_mesh_cell_creation():
    points, grid = get_star_cube_data()
    define_region = Region([0,0,0], [1, 1, 1], dim=3)
    target_region = Region([0,0,0], [1, 1, 1], dim=3)
    cell1 = StrutCell(define_region, points, grid)
    path, meta = cell1.create(
        target_region, diameters=0.2, mesh_size=0.05,  
        file_name="../models/star_cube.msh"
    )
    print(f"Star cube cell created: {path}")

if __name__ == "__main__":
    test_2d_strut_cell_creation() 
    test_2d_mesh_cell_creation()
    test_3d_strut_cell_creation()
    test_3d_mesh_cell_creation()
