import numpy as np
import pyvista as pv
import meshio
from microgen import Tpms

def schwarz_p(X, Y, Z, t=0.0):
    """Schwarz P surface"""
    return np.cos(X) + np.cos(Y) + np.cos(Z) + t
    
def schwarz_d(X, Y, Z, t=0.0):
    """Schwarz D surface"""
    return (np.cos(X) * np.cos(Y) * np.cos(Z) - 
            np.sin(X) * np.sin(Y) * np.sin(Z) + t)

def implicit_to_gmsh_volume(implicit_func, bounds, resolution, output_prefix, t=0.0):
    """
    Convert implicit function to Gmsh volume mesh
    
    Parameters:
    -----------
    implicit_func : function
        Implicit function f(X,Y,Z,t) where surface is at f=0
    bounds : tuple
        ((xmin, xmax), (ymin, ymax), (zmin, zmax))
    resolution : int
        Grid resolution for sampling
    output_prefix : str
        Prefix for output files
    t : float
        Parameter for implicit function
    """
    
    # Step 1: Create sampling grid
    (xmin, xmax), (ymin, ymax), (zmin, zmax) = bounds
    grid = pv.ImageData(
        dimensions=(resolution, resolution, resolution),
        spacing=(
            (xmax - xmin) / (resolution - 1),
            (ymax - ymin) / (resolution - 1),
            (zmax - zmin) / (resolution - 1)
        ),
        origin=(xmin, ymin, zmin)
    )
    
    # Step 2: Evaluate implicit function on grid
    x, y, z = grid.points.T
    values = implicit_func(x, y, z, t)
    grid.point_data['values'] = values
    
    # Step 3: Extract isosurface at level=0
    print("Extracting isosurface...")
    surface = grid.contour(isosurfaces=[0.0])
    
    # Clean up the mesh
    surface = surface.clean()
    surface = surface.triangulate()
    
    print(f"Surface mesh: {surface.n_points} points, {surface.n_cells} triangles")
    
    # Step 4: Save surface as STL
    stl_file = f"{output_prefix}.stl"
    surface.save(stl_file)
    print(f"Saved surface to {stl_file}")
    
    # Step 5: Create Gmsh .geo file that references the STL and creates volume
    geo_file = f"{output_prefix}.geo"
    with open(geo_file, 'w') as f:
        f.write(f"""// Gmsh geometry file generated from implicit function
// Surface extracted from: {implicit_func.__name__}

// Merge the STL surface
Merge "{stl_file}";

// Create surface loop from the merged surface
Surface Loop(1) = {{1}};

// Create volume from surface loop
Volume(1) = {{1}};

// Mesh size parameters
Mesh.CharacteristicLengthMin = 0.1;
Mesh.CharacteristicLengthMax = 0.3;

// Generate 3D mesh
Mesh 3;

// Optional: Optimize mesh quality
Mesh.Optimize = 1;
Mesh.OptimizeNetgen = 1;
""")
    
    print(f"Created Gmsh .geo file: {geo_file}")
    print(f"\nTo generate the volume mesh, run:")
    print(f"  gmsh {geo_file} -3 -o {output_prefix}.msh")
    
    return surface, geo_file


# Example usage
if __name__ == "__main__":
    # Test with Schwarz P surface
    print("=" * 60)
    print("Generating Schwarz P surface mesh...")
    print("=" * 60)
    
    bounds = ((0, 2*np.pi), (0, 2*np.pi), (0, 2*np.pi))
    resolution = 50  # Increase for finer mesh
    
    surface_p, geo_p = implicit_to_gmsh_volume(
        schwarz_p,
        bounds=bounds,
        resolution=resolution,
        output_prefix="schwarz_p",
        t=0.0
    )
    
    print("\n" + "=" * 60)
    print("Generating Schwarz D surface mesh...")
    print("=" * 60)
    
    surface_d, geo_d = implicit_to_gmsh_volume(
        schwarz_d,
        bounds=bounds,
        resolution=resolution,
        output_prefix="schwarz_d",
        t=0.0
    )
    
    print("\n" + "=" * 60)
    print("NEXT STEPS:")
    print("=" * 60)
    print("Run these commands to generate volume meshes:")
    print(f"  gmsh schwarz_p.geo -3 -o schwarz_p.msh")
    print(f"  gmsh schwarz_d.geo -3 -o schwarz_d.msh")
    print("\nThe .msh files will contain tetrahedral volume meshes.")