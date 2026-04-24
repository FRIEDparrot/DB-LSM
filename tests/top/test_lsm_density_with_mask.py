import os
import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem, io
from dolfinx.mesh import compute_midpoints

from cellgen.sdf import normalize_levelset
from cellgen.top.lsm_density import level_set_to_density
from cellgen.utils import min_mesh_size


def test_level_set_to_density_with_mask():
    r"""
    Verify excluded-region mapping follows the level-set sign and that
    the design region preserves solid density for deep material.
    """
    comm = MPI.COMM_SELF
    msh = mesh.create_rectangle(
        comm,
        points=[[0.0, 0.0], [2.0, 1.0]],
        n=[40, 20],
        cell_type=mesh.CellType.triangle,
    )

    V_phi = fem.functionspace(msh, ("CG", 1))
    phi = fem.Function(V_phi)

    center = np.array([1.0, 0.5])
    radius = 0.1

    def sdf(x):
        return radius - np.sqrt((x[0] - center[0]) ** 2 + (x[1] - center[1]) ** 2)

    phi.interpolate(sdf)
    h_min = min_mesh_size(msh)
    phi = normalize_levelset(phi, h_min, factor=1.0)

    V_rho = fem.functionspace(msh, ("DG", 0))

    tdim = msh.topology.dim
    num_cells_local = msh.topology.index_map(tdim).size_local
    cells = np.arange(num_cells_local, dtype=np.int32)
    midpoints = compute_midpoints(msh, tdim, cells)
    elem_mask = midpoints[:, 0] >= 1.0

    rho_min = 1e-3
    rho_max = 1.0
    rho, _, _ = level_set_to_density(
        phi=phi,
        V_rho=V_rho,
        vol_frac=0.3,
        rho_min=rho_min,
        rho_max=rho_max,
        elem_mask=elem_mask,
    )

    phi_dg0 = fem.Function(V_rho)
    phi_dg0.interpolate(phi)
    phi_dg0.x.scatter_forward()

    elem_mask_fn = fem.Function(V_rho, name="elem_mask")
    elem_mask_fn.x.array[:num_cells_local] = elem_mask.astype(np.float64)
    elem_mask_fn.x.scatter_forward()

    out_dir = os.path.dirname(os.path.realpath(__file__))
    out_path = os.path.join(out_dir, "test_lsm_density_with_mask.xdmf")
    with io.XDMFFile(comm, out_path, "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(phi_dg0, 0.0)
        xdmf.write_function(rho, 0.0)
        xdmf.write_function(elem_mask_fn, 0.0)

    rho_vals = rho.x.array
    masked_void = (~elem_mask) & (phi_dg0.x.array < 0.0)
    assert masked_void.any(), "No void cells found in excluded region."
    assert np.allclose(rho_vals[masked_void], rho_min, atol=1e-6)

    deep_solid = elem_mask & (phi_dg0.x.array > 0.5)
    assert deep_solid.any(), "No deep solid cells found in design region."
    assert np.all(rho_vals[deep_solid] > rho_max - 2e-2)
