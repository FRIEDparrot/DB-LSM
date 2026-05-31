import numpy as np
import struct
from dolfinx import fem, mesh
from mpi4py import MPI
from skimage.measure import marching_cubes
import meshio 
 
def export_stl(
    phi: fem.Function,
    level_set_value: float = 0.0,
    filename: str = "level_set_surface.stl",
) -> None:
    """
    Export a level-set function as an STL file.
 
    The STL file contains the isosurface of ``phi`` at ``level_set_value``
    (i.e. the surface where phi == level_set_value).  Works for both 2-D
    meshes (exports the 1-D contour as degenerate triangles) and 3-D meshes.
 
    Strategy
    --------
    1.  Interpolate ``phi`` onto a regular Cartesian grid that covers the
        bounding box of the mesh.
    2.  Run Marching Cubes (scikit-image) on that grid to extract triangles.
    3.  Write the triangles to a binary STL file.
 
    Parameters
    ----------
    phi             : dolfinx.fem.Function
        Level-set field (scalar).
    level_set_value : float
        The isovalue to extract (default 0.0).
    filename        : str
        Output path for the STL file.
    """
    # ------------------------------------------------------------------
    # 1.  Determine the mesh bounding box (works in parallel: reduce over
    #     all MPI ranks so every rank uses the same global box).
    # ------------------------------------------------------------------
    msh: mesh.Mesh = phi.function_space.mesh
    gdim: int = msh.geometry.dim
 
    if gdim not in (2, 3):
        raise ValueError(f"Mesh geometric dimension must be 2 or 3, got {gdim}.")
 
    coords = msh.geometry.x  # shape (n_local_nodes, 3)
    local_min = coords.min(axis=0)
    local_max = coords.max(axis=0)
 
    comm = msh.comm
    global_min = np.zeros(3)
    global_max = np.zeros(3)
    comm.Allreduce(local_min, global_min, op=MPI.MIN)
    comm.Allreduce(local_max, global_max, op=MPI.MAX)
 
    # ------------------------------------------------------------------
    # 2.  Build a uniform Cartesian grid.
    # ------------------------------------------------------------------
    # Resolution: ~80 cells per axis (cheap but decent for most uses).
    # Users can increase this by calling with a finer mesh or subclassing.
    N = 80  # grid cells per axis
 
    xi = np.linspace(global_min[0], global_max[0], N + 1)
    yi = np.linspace(global_min[1], global_max[1], N + 1)
 
    if gdim == 3:
        zi = np.linspace(global_min[2], global_max[2], N + 1)
        XX, YY, ZZ = np.meshgrid(xi, yi, zi, indexing="ij")
        grid_points = np.column_stack(
            [XX.ravel(), YY.ravel(), ZZ.ravel()]
        )
    else:
        # 2-D mesh: fix z = 0
        XX, YY = np.meshgrid(xi, yi, indexing="ij")
        ZZ = np.zeros_like(XX)
        grid_points = np.column_stack(
            [XX.ravel(), YY.ravel(), np.zeros(XX.size)]
        )

     # ------------------------------------------------------------------
    # 3.  Evaluate phi at every grid point via DOLFINx point-evaluation.
    # ------------------------------------------------------------------
    # dolfinx >= 0.7: use fem.Function.eval / BoundingBoxTree
    from dolfinx.geometry import bb_tree, compute_collisions_points, compute_colliding_cells
 
    tree = bb_tree(msh, msh.topology.dim)
 
    # Find which cells contain each point (returns ragged structure)
    cell_candidates = compute_collisions_points(tree, grid_points)
    colliding = compute_colliding_cells(msh, cell_candidates, grid_points)
 
    n_pts = grid_points.shape[0]
    phi_vals = np.full(n_pts, np.nan)
 
    # Evaluate only at points with a found cell; leave NaN elsewhere
    for i in range(n_pts):
        cells_i = colliding.links(i)
        if len(cells_i) > 0:
            val = phi.eval(grid_points[i : i + 1], cells_i[:1])
            phi_vals[i] = val[0]
 
    # Fill NaN (points outside mesh) with a large positive value so they
    # are treated as "outside" by marching cubes.
    nan_mask = np.isnan(phi_vals)
    if nan_mask.any():
        fill_val = phi_vals[~nan_mask].max() if (~nan_mask).any() else 1.0
        phi_vals[nan_mask] = abs(fill_val) + 1.0
 
    # Reshape to grid
    if gdim == 3:
        vol = phi_vals.reshape(N + 1, N + 1, N + 1)
    else:
        vol = phi_vals.reshape(N + 1, N + 1)
        # Duplicate along z-axis so marching cubes can run
        vol = np.stack([vol, vol], axis=-1)
 
    # ------------------------------------------------------------------
    # 4.  Run Marching Cubes.
    # ------------------------------------------------------------------
    spacing_x = (global_max[0] - global_min[0]) / N
    spacing_y = (global_max[1] - global_min[1]) / N
    if gdim == 3:
        spacing_z = (global_max[2] - global_min[2]) / N
    else:
        spacing_z = spacing_x  # dummy
 
    spacing = (spacing_x, spacing_y, spacing_z)
 
    verts, faces, normals, _ = marching_cubes(
        vol,
        level=level_set_value,
        spacing=spacing,
    )
 
    # Translate vertices from local-grid origin to world coordinates
    verts[:, 0] += global_min[0]
    verts[:, 1] += global_min[1]
    if gdim == 3:
        verts[:, 2] += global_min[2]
    else:
        verts[:, 2] = 0.0  # keep flat in z
 
    # ------------------------------------------------------------------
    # 5.  Write binary STL (only on rank 0).
    # ------------------------------------------------------------------
    if comm.rank == 0:
        _write_binary_stl(filename, verts, faces, normals)
        print(
            f"[export_stl] Wrote {len(faces)} triangles to '{filename}'."
        )

def _write_binary_stl(
    filename: str,
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
) -> None:
    """Write a binary STL file from vertex/face/normal arrays."""
    n_triangles = len(faces)
    with open(filename, "wb") as fh:
        # 80-byte header (arbitrary text)
        header = b"Binary STL exported from DOLFINx level-set"
        fh.write(header.ljust(80, b"\x00"))
        # Number of triangles (uint32)
        fh.write(struct.pack("<I", n_triangles))
        # Each triangle: 12 floats (normal + 3 vertices) + 2-byte attribute
        for k in range(n_triangles):
            nx, ny, nz = normals[k]
            v0 = verts[faces[k, 0]]
            v1 = verts[faces[k, 1]]
            v2 = verts[faces[k, 2]]
            fh.write(
                struct.pack(
                    "<12fH",
                    nx, ny, nz,
                    v0[0], v0[1], v0[2],
                    v1[0], v1[1], v1[2],
                    v2[0], v2[1], v2[2],
                    0,  # attribute byte count
                )
            )