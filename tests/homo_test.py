from cellgen.homo import CellHomogenization, HomogenizationVisualizer
import gmsh 

import os  
os.chdir(os.path.dirname(os.path.abspath(__file__)))

def test_3d_homo():    
    # only use cube cell for test
    filename  = "./star_cube.msh"
    E = 200e9 # Young's modulus in Pa
    nu = 0.3  # Poisson's ratio
    homo = CellHomogenization(filename, E, nu)
    print("begin solving homogenization")
    C_H = homo.solve_homogenization()
    print(C_H)  # Effective stiffness tensor (in GPa)
    
    visualizer = HomogenizationVisualizer(C_H)
    visualizer.plot_directional_young_modulus_3d(resolution=100)
    
def test_2d_homo():
    

if __name__ == "__main__":
    main() 