import numpy as np
import os 

from cellgen.homo import HomogenizationVisualizer

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def main():
    # Test with 3D isotropic material
    print("\n" + "="*70)
    print("TESTING 3D VISUALIZATION")
    print("="*70)
    
    CH_3d = np.array([
        [15.5351, 1.3104, 1.3104, 0.0, 0.0, 0.0],
        [1.3104, 15.5351, 1.3104, 0.0, 0.0, 0.0],
        [1.3104, 1.3104, 15.5351, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.7504, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.7504, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.7504],
    ])
    
    visualizer_3d = HomogenizationVisualizer(CH_voigt=CH_3d, dim=3, cell_name="test_3d_cell")
    
    # Individual plots
    visualizer_3d.plot_voigt_matrix()
    visualizer_3d.plot_engineering_constants_comparison(reference_E=210e9, reference_nu=0.3)
    visualizer_3d.plot_directional_young_modulus_3d(resolution=50)  # Lower resolution for speed
    visualizer_3d.plot_anisotropy_analysis()
    
    # Test with 2D orthotropic material
    print("\n" + "="*70)
    print("TESTING 2D VISUALIZATION")
    print("="*70)
    
    # Example 2D stiffness matrix (orthotropic)
    CH_2d = np.array([
        [150e9, 5e9, 0.0],
        [5e9, 80e9, 0.0],
        [0.0, 0.0, 30e9]
    ])
    
    visualizer_2d = HomogenizationVisualizer(CH_voigt=CH_2d, dim=2, cell_name="test_2d_cell")
    
    # Individual plots
    visualizer_2d.plot_voigt_matrix()
    visualizer_2d.plot_engineering_constants_comparison(reference_E=100e9, reference_nu=0.25)
    visualizer_2d.plot_directional_young_modulus(resolution=200, style='polar')
    visualizer_2d.plot_directional_young_modulus(resolution=200, style='cartesian')
    visualizer_2d.plot_anisotropy_analysis()
    visualizer_2d.plot_poisson_ratio_directional_2d(resolution=200)
    visualizer_2d.plot_shear_modulus_directional_2d(resolution=200)
    
    # Generate full reports
    print("\n" + "="*70)
    print("GENERATING FULL REPORTS")
    print("="*70)
    
    # Uncomment to save reports
    visualizer_3d.create_full_report(reference_E=210e9, reference_nu=0.3, 
                                      resolution=80, save_dir='./reports/3d_cell')
    visualizer_2d.create_full_report(reference_E=100e9, reference_nu=0.25, 
                                      resolution=200, save_dir='./reports/2d_cell')
    
    # Example usage and testing
if __name__ == '__main__':
    main()