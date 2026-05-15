from dolfinx import fem, mesh, io
import numpy as np
from mpi4py import MPI
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from cellgen.cells import (
    StrutCell,
    CellSectionType,
    write_strut_lsf,
    build_cell_density,
    build_strut_levelset,
)
from cellgen.cells.data import get_diamond_data_2d
from cellgen.utils import Region


def test_write_lsf_to_separate_mesh():
    cell_region = Region([0.0, 0.0], [1.0, 1.0], dim=2)
    points, grid = get_diamond_data_2d(t=0.1)
    cell = StrutCell(region=cell_region, points=points, grid=grid)
    out_path = "./cell_lsf_direct_test.xdmf"
    msh, phi_fn = write_strut_lsf(
        cell=cell,
        out_path=out_path,
        resolution=(32, 32),
        diameter=0.1,
        section=CellSectionType.CIRCLE,
    )
    assert msh.topology.dim == cell.dim, "Mesh dimension should match cell dimension."
    assert phi_fn.x.array.size > 0, "Level-set function must contain nodal values."
    assert np.isfinite(phi_fn.x.array).all(), "Level-set function contains non-finite values."
    assert os.path.exists(out_path), f"Expected output file was not created: {out_path}"


def test_build_density_and_levelset_on_offset_mesh():
    # User-requested target mesh region.
    target_region = Region([-1.55, 0.0], [1.55, 1.0], dim=2)
    placed_region = Region([-1.5, 0.0], [-0.5, 1.0], dim=2)
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [[target_region.xmin, target_region.ymin], [target_region.xmax, target_region.ymax]],
        [124, 124],
        cell_type=mesh.CellType.quadrilateral,
    )
    V0 = fem.functionspace(msh, ("DG", 0))
    V1 = fem.functionspace(msh, ("CG", 1))

    # Cell definition region should stay canonical [0, 1] x [0, 1].
    cell_region = Region([0.0, 0.0], [1.0, 1.0], dim=2)
    points, grid = get_diamond_data_2d(t=0.1)
    cell = StrutCell(region=cell_region, points=points, grid=grid)

    rho_fn = build_cell_density(
        cell=cell,
        V0=V0,
        dst_region=placed_region,
        resolution=(32, 32),
        diameter=0.1,
    )
    phi_fn = build_strut_levelset(
        cell=cell,
        V1=V1,
        region=placed_region,
        resolution=(32, 32),
        diameter=0.1,
    )

    assert rho_fn.x.array.size > 0, "Density field must contain values."
    assert phi_fn.x.array.size > 0, "Level-set field must contain values."
    assert np.isfinite(rho_fn.x.array).all(), "Density field contains non-finite values."
    assert np.isfinite(phi_fn.x.array).all(), "Level-set field contains non-finite values."
    assert np.any(rho_fn.x.array > 0.0), "Density field has no solid elements in target placement."

    with io.XDMFFile(MPI.COMM_WORLD, "cell_test_offset.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        rho_fn.name="density"
        phi_fn.name="levelset"
        xdmf.write_function(rho_fn)
        xdmf.write_function(phi_fn)

def main():
    test_write_lsf_to_separate_mesh()
    test_build_density_and_levelset_on_offset_mesh()


if __name__ == "__main__":
    main()
