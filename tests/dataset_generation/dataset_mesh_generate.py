import numpy as np 
from cellgen.conn.basic_cell_conn import (
    CubicConn, 
    BCCConn,
    FCCConn,
    DiamondConn,
    OctetTrussConn, 
    OctahedronConn,
    CuboctahedronConn,
    TruncatedCubeConn,
    TruncatedOctahedronConn, 
    TruncatedCuboctahedronConn,
    TruncatedCuboctahedronConn,
    RhombicCuboctahedronConn,
    RhombicDodecahedronConn,
)
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Define all cell types with their names
cell_types = {
    'Cubic': CubicConn,
    'BCC': BCCConn,
    'FCC': FCCConn,
    'Diamond': DiamondConn,
    'OctetTruss': OctetTrussConn,
    'Octahedron': OctahedronConn,
    'Cuboctahedron': CuboctahedronConn,
    'TruncatedOctahedron': TruncatedOctahedronConn,
    'TruncatedCube': TruncatedCubeConn,
    'TruncatedCuboctahedron': TruncatedCuboctahedronConn,
    'RhombicCuboctahedron': RhombicCuboctahedronConn,
    'RhombicDodecahedron': RhombicDodecahedronConn,
}

"""
Generate the radius set for cell generation. 
"""
radius_set = np.arange(0.03, 0.16, 0.01) 

output_dir = "./mesh_data"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Generate cells for each type and radius
for cell_name, cell_conn in cell_types.items():
    print(f"Generating {cell_name} cells...")
    os.makedirs(f"{output_dir}/{cell_name}", exist_ok=True)
    for r in radius_set:
        cell_name = cell_name.replace(" ", "_")
        cell_shape = cell_conn.generate(strut_radius = r)
        cell_shape.export(f"{output_dir}/{cell_name}/{cell_name}_r{r:.2f}.stl")
        print(f"genertate to: {output_dir}/{cell_name}/{cell_name}_r{r:.2f}.stl")
