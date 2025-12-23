import mesh_to_sdf
from cellgen.implicit.mesh_sdf import compute_sdf_by_mesh, load_mesh_from_file
import microgen
from microgen import (
    Rve,
    Phase,
)
from microgen.shape.strut_lattice import (
    AbstractLattice,
    Cubic,
    Diamond,
    FaceCenteredCubic,
    Octahedron,
)
from microgen.shape.surface_functions import (
    gyroid, 
    schwarzD,
    schwarzP,
)
import cadquery as cq
import os
import gmsh
from microgen.shape.tpms import Tpms 
from microgen.mesh import mesh

os.chdir(os.path.dirname(__file__))

"""
Example file for microgen usage
"""

r1 = Rve()

# cubic_cad = cubic_lattice.generate()
# # Save to STEP file
# cq.exporters.export(cubic_cad, "cubic_lattice.step")

lattice2 = Tpms(
    surface_function=schwarzP,
    cell_size=10.0,
    resolution=20,
    offset=0,
)

lattice2_cad = lattice2.generate(type_part="upper skeletal")
file1 = "schwarzP_lattice.step"
cq.exporters.export(lattice2_cad, file1)

mesh1 = mesh(file1, size=1, order=1, output_file="schwarzP_lattice.msh", list_phases=[])
print("Mesh saved to schwarzP_lattice.msh")


gmsh.open("schwarzP_lattice.msh")

mesh, _ = load_mesh_from_file("schwarzP_lattice.msh")
compute_sdf_by_mesh(mesh, resolution=32)
