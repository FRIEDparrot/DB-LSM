import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh
import ufl

from cellgen.materials import StructuralSteel
from cellgen.benchmarks.init_holes import initialize_holes
from cellgen.sdf import normalize_levelset
from cellgen.utils import Region, min_mesh_size
from pyinstrument import Profiler

"""
3D plate-support benchmark.

Domain size is 0.8 x 0.8 x 0.25 m with a 50 x 50 x 30 hexahedral mesh.
Boundary conditions:
- Top plate region (thickness 0.05 m) fixed.
- Bottom-center support patch (0.4 x 0.4 m) fixed.
Load:
- Top surface load boundary tag for external traction application.
"""


def initialize_plate_support_3d(
    L: float = 0.8,
    W: float = 0.8,
    H: float = 0.25,
    elx: int = 50,
    ely: int = 50,
    elz: int = 30,
    top_plate_thickness: float = 0.05,
    bottom_support_size: float = 0.4,
    hole_x: int = 9,
    hole_y: int = 9,
    hole_z: int = 3,
    radius: float = 0.02,
):
    """
    Initialize a 3D plate-support benchmark problem.

    :param L: Domain length in x direction.
    :param W: Domain width in y direction.
    :param H: Domain height in z direction.
    :param elx: Number of mesh elements in x direction.
    :param ely: Number of mesh elements in y direction.
    :param elz: Number of mesh elements in z direction.
    :param top_plate_thickness: Thickness of the fixed top plate region.
    :param bottom_support_size: Side length of the fixed bottom-center square patch.
    :param hole_x: Number of initial holes in x direction.
    :param hole_y: Number of initial holes in y direction.
    :param hole_z: Number of initial holes in z direction.
    :param radius: Initial hole radius for level-set initialization.
    :return: material, mesh, scalar space, displacement space, phi0, bcs, ds_load.
    """
    if not (0.0 < top_plate_thickness <= H):
        raise ValueError("top_plate_thickness must satisfy 0 < top_plate_thickness <= H.")
    if not (0.0 < bottom_support_size <= min(L, W)):
        raise ValueError("bottom_support_size must satisfy 0 < bottom_support_size <= min(L, W).")

    msh = mesh.create_box(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0, 0.0], [L, W, H]]),
        n=[elx, ely, elz],
        cell_type=mesh.CellType.hexahedron,
    )

    mat = StructuralSteel
    V1 = fem.functionspace(msh, ("P", 1))
    V2 = fem.functionspace(msh, ("P", 1, (msh.geometry.dim,)))

    phi0 = fem.Function(V1)
    phi0.x.array[:] = 1.0
    phi0 = initialize_holes(
        phi0=phi0,
        region=Region([0.0, 0.0, 0.0], [L, W, H], dim=3),
        holes=(hole_x, hole_y, hole_z),
        radius=radius,
        void_factors=(2.5, 2.5, 1.2),
    )
    phi0 = normalize_levelset(phi0, h_min=min_mesh_size(msh))

    bottom_center_xmin = (L - bottom_support_size) / 2.0
    bottom_center_xmax = (L + bottom_support_size) / 2.0
    bottom_center_ymin = (W - bottom_support_size) / 2.0
    bottom_center_ymax = (W + bottom_support_size) / 2.0

    # Fixed bottom-center patch of size bottom_support_size x bottom_support_size.
    def fixed_bottom_center(xx):
        return (
            np.isclose(xx[2], 0.0, atol=1e-6)
            & (xx[0] >= bottom_center_xmin - 1e-10)
            & (xx[0] <= bottom_center_xmax + 1e-10)
            & (xx[1] >= bottom_center_ymin - 1e-10)
            & (xx[1] <= bottom_center_ymax + 1e-10)
        )

    # Load boundary at the top plate.
    def load_top_plate(xx):
        return np.isclose(xx[2], H, atol=1e-6)

    all_boundary_facets = mesh.locate_entities_boundary(msh, 2, lambda xx: np.full(xx.shape[1], True))
    facet_midpoints = mesh.compute_midpoints(msh, 2, all_boundary_facets)
    top_plate_mask = facet_midpoints[:, 2] >= (H - top_plate_thickness - 1e-10)
    top_facets = all_boundary_facets[top_plate_mask]
    bottom_center_facets = mesh.locate_entities_boundary(msh, 2, fixed_bottom_center)

    fixed_top_dofs = fem.locate_dofs_topological(V2, 2, top_facets)
    fixed_bottom_center_dofs = fem.locate_dofs_topological(V2, 2, bottom_center_facets)

    bc_top = fem.dirichletbc(fem.Constant(msh, (0.0, 0.0, 0.0)), fixed_top_dofs, V2)
    bc_bottom_center = fem.dirichletbc(
        fem.Constant(msh, (0.0, 0.0, 0.0)), fixed_bottom_center_dofs, V2
    )
    bcs = [bc_top, bc_bottom_center]

    load_boundary = mesh.locate_entities_boundary(msh, 2, load_top_plate)
    ds_load = ufl.Measure(
        "ds",
        domain=msh,
        subdomain_data=mesh.meshtags(
            msh,
            2,
            load_boundary,
            np.full(len(load_boundary), 1, dtype=np.int32),
        ),
        subdomain_id=1,
    )

    return mat, msh, V1, V2, phi0, bcs, ds_load


if __name__ == "__main__":
    import os
    from dolfinx.io import XDMFFile

    os.chdir(os.path.dirname(__file__))
    profiler = Profiler()
    profiler.start()
    mat, msh, V1, V2, phi0, bcs, ds_load = initialize_plate_support_3d()
    
    with XDMFFile(msh.comm, "plate_support_3d.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        phi0.name = "phi0"
        xdmf.write_function(phi0)

    profiler.stop()
    with open("3d_reinitialize_profile.html", "w") as f:
        f.write(profiler.output_html())
