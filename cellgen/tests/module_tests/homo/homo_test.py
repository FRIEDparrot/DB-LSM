from cellgen.homo import CellHomogenization, HomogenizationVisualizer
from cellgen.utils import Region
import gmsh 
import os  

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def test_3d_homo():    
    # only use cube cell for test
    filename  = "../models/star_cube.msh"
    E = 210e9 # Young's modulus in Pa
    nu = 0.3  # Poisson's ratio
    
    target_region = Region([0,0,0], [1, 1, 1], dim=3)
    homo = CellHomogenization(filename, E, nu, unit_scale="mm", region=target_region)
    C_H = homo.solve_homogenization()
    print(C_H)  # Effective stiffness tensor (in GPa)
    
    visualizer = HomogenizationVisualizer(C_H)
    visualizer.plot_directional_young_modulus_3d(resolution=100)
    

if __name__ == "__main__":
    test_3d_homo()