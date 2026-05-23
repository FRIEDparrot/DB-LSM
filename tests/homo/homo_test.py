import os  
from cellgen.homo import CellHomogenization, HomogenizationVisualizer
from cellgen.utils import Region

os.chdir(os.path.dirname(os.path.abspath(__file__)))

E = 210e9 # Young's modulus in Pa
nu = 0.3  # Poisson's ratio

def test_2d_homo():
    filename = "./models/test_2d_cell.msh" 
    target_region = Region([0, 0], [1, 1], dim=2)
    homo = CellHomogenization(filename, E, nu,  dim=2, region=target_region, unit_scale="mm")
    C_H = homo.solve_homogenization()
    print(C_H)  # 3 x 3 
    visualizer = HomogenizationVisualizer(C_H, dim=2)
    visualizer.plot_anisotropy_analysis(save_path="./2d_anisotropy.png")
    visualizer.plot_directional_young_modulus(save_path="./2d_youngs_modulus.png")
    
def test_3d_homo():
    # only use cube cell for test
    filename  = "./models/star_cube.msh"    
    target_region = Region([0,0,0], [1, 1, 1], dim=3)
    homo = CellHomogenization(filename, E, nu, dim=3, region=target_region, unit_scale="mm")
    C_H = homo.solve_homogenization()
    print(C_H)  # 6 x 6 Effective stiffness tensor (in GPa)
    visualizer = HomogenizationVisualizer(C_H, dim=3)
    # visualizer.plot_anisotropy_analysis()
    visualizer.plot_directional_young_modulus(plane="xy",  resolution=100, save_path="3d_directional_youngs_xy.png")
    visualizer.plot_directional_young_modulus(plane="3d", save_path="3d_directional_youngs.png")

if __name__ == "__main__":
    test_2d_homo()
    test_3d_homo()