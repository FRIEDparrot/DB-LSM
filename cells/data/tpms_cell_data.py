import numpy as np

def schwarz_p(X, Y, Z, t=0.0):
    m =  np.cos(X) + np.cos(Y) + np.cos(Z) + t
    return m
    
def schwarz_d(X, Y, Z, t=0.0):
    """Schwarz D surface"""
    return (np.cos(X) * np.cos(Y) * np.cos(Z) - 
            np.sin(X) * np.sin(Y) * np.sin(Z) + t)

def schoen_df(x, y, z, t=0.0):
    m =  8 * np.cos(x) * np.cos(y) * np.cos(z) - (
            np.cos(2 * x) * np.cos(2 * y) + np.cos(2 * x) * np.cos(2 * z) + np.cos(2 * y) * np.cos(2 * z)
        ) + t
    return m 

def gyroid(X, Y, Z, t=0.0):
    m = np.sin(X) * np.cos(Y) + np.sin(Y) * np.cos(Z) + np.sin(Z) * np.cos(X) + t
    return m


import gmsh 
from skimage.measure import marching_cubes

def main():
    gmsh.initialize()
    gmsh.model.add("periodic_tpms")
    
    resolution = 128
    # Create one unit cell [0, 2π]
    L = np.pi * 2
    x = np.linspace(0, L, resolution)
    y = np.linspace(0, L, resolution)
    z = np.linspace(0, L, resolution)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    
    F = schwarz_p(X, Y, Z) 
    verts, faces, _, _ = marching_cubes(F, level=0, spacing=(L/resolution, L/resolution, L/resolution))
    
    print(verts, faces)
    # test a visuialization
    from cellgen.plot.plotter import ImplicitPlotter
    plotter = ImplicitPlotter(resolution)
    plotter.plot(F)
    
if __name__ == "__main__": 
    main()