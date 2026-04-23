import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem, io
from dolfinx.mesh import compute_midpoints

from cellgen.utils.msc import node_mask_from_elem_mask

import os

os.chdir(os.path.dirname(os.path.realpath(__file__)))

def test_mask_cast():
    comm = MPI.COMM_WORLD

    # ── mesh ──────────────────────────────────────────────────────────────
    nx, ny = 30, 30
    msh = mesh.create_rectangle(
        comm,
        points=[[0.0, 0.0], [0.5, 0.5]],
        n=[nx, ny],
        cell_type=mesh.CellType.triangle,
    )
    tdim = msh.topology.dim
    V0 = fem.functionspace(msh, ("DG", 0))
    V1 = fem.functionspace(msh, ("CG", 1))

    # ── element mask (L-bracket: top-right 0.3×0.3 → False) ───────────────
    num_cells_local = msh.topology.index_map(tdim).size_local
    cells = np.arange(num_cells_local, dtype=np.int32)
    midpoints = compute_midpoints(msh, tdim, cells)

    elem_mask = np.ones(num_cells_local, dtype=bool)
    in_cutout = (midpoints[:, 0] > 0.2) & (midpoints[:, 1] > 0.2)
    elem_mask[in_cutout] = False

    # ── node mask via msc utility ──────────────────────────────────────────
    node_mask = node_mask_from_elem_mask( V1, elem_mask)

    # ── pack into functions for visualization ──────────────────────────────
    elem_mask_fn = fem.Function(V0, name="elem_mask")
    elem_mask_fn.x.array[:num_cells_local] = elem_mask.astype(np.float64)
    elem_mask_fn.x.scatter_forward()

    num_dofs_local = V1.dofmap.index_map.size_local
    node_mask_fn = fem.Function(V1, name="node_mask")
    node_mask_fn.x.array[:num_dofs_local] = node_mask[:num_dofs_local].astype(np.float64)
    node_mask_fn.x.scatter_forward()

    # ── write XDMF ────────────────────────────────────────────────────────
    with io.XDMFFile(comm, "test_mask_cast.xdmf", "w") as xf:
        xf.write_mesh(msh)
        xf.write_function(elem_mask_fn, 0.0)
        xf.write_function(node_mask_fn, 0.0)

    # ── sanity checks ──────────────────────────────────────────────────────
    cutout_cells = int(in_cutout.sum())
    design_cells = int(elem_mask.sum())
    assert cutout_cells > 0,   "cutout region produced no masked-out cells"
    assert design_cells > 0,   "L-bracket body is empty"
    assert cutout_cells + design_cells == num_cells_local

    # Every node in the cutout-only zone must be False in node_mask.
    # Nodes on the cutout boundary may be True (they touch a design element).
    # At minimum the node mask must not exceed the element mask in coverage.
    dofmap = V1.dofmap
    cutout_cells_idx = np.where(in_cutout)[0]
    interior_cutout_dofs = set.intersection(
        *[set(dofmap.cell_dofs(c).tolist()) for c in cutout_cells_idx]
    ) if len(cutout_cells_idx) else set()
    for dof in interior_cutout_dofs:
        assert not node_mask[dof], (
            f"DOF {dof} is interior to the cutout but was marked True in node_mask"
        )

    print(f"Cells total : {num_cells_local}")
    print(f"  design    : {design_cells}")
    print(f"  cutout    : {cutout_cells}")
    print(f"Nodes total : {num_dofs_local}")
    print(f"  design    : {int(node_mask[:num_dofs_local].sum())}")
    print("XDMF written → test_mask_cast.xdmf  (open with ParaView)")
    
    
if __name__ == "__main__":
    test_mask_cast()