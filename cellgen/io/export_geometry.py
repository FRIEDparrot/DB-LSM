from __future__ import annotations

from pathlib import Path

import meshio
import numpy as np
import pyvista as pv
from dolfinx import fem, plot
from mpi4py import MPI
from skimage.measure import marching_cubes

from cellgen.utils import is_cg1_space, is_dg0_space


def extract_level_set_surface(
    phi: fem.Function,
    level_set_value: float = 0.0,
    method: str = "auto",
    grid_resolution: int = 80,
    pad_boundary: bool = True,
    pad_value: float = -1.0,
    padding_cells: int = 1,
) -> pv.PolyData:
    r"""
    Extract the iso-surface :math:`\phi = c` from a level-set field.

    The preferred path without padding is to contour directly on the original
    finite-element mesh. This preserves the native geometry and works for both
    structured and unstructured meshes when ``phi`` is represented by nodal
    values such as ``CG1``. When boundary padding is enabled, extraction uses a
    sampled marching-cubes volume with an artificial exterior layer so that the
    zero iso-surface can close cleanly near the domain boundary.

    Parameters
    ----------
    phi : dolfinx.fem.Function
        Scalar level-set field.
    level_set_value : float, optional
        Iso-value to extract.
    method : {"auto", "native", "marching_cubes"}, optional
        Extraction method. ``"auto"`` uses the native-mesh contour when
        possible and falls back to marching cubes otherwise.
    grid_resolution : int, optional
        Background-grid resolution per axis for the marching-cubes fallback.
    pad_boundary : bool, optional
        Add an exterior padding layer around the sampled mesh domain.
    pad_value : float, optional
        Field value assigned to padded samples outside the mesh.
    padding_cells : int, optional
        Number of exterior sampling layers added on each side when
        ``pad_boundary`` is enabled.

    Returns
    -------
    pyvista.PolyData
        Extracted surface or contour geometry.
    """
    normalized_method = method.lower()
    if normalized_method not in {"auto", "native", "marching_cubes"}:
        raise ValueError(
            "method must be one of {'auto', 'native', 'marching_cubes'}"
        )

    V = phi.function_space
    if normalized_method in {"auto", "native"} and is_cg1_space(V) and not pad_boundary:
        return _extract_surface_native(phi, level_set_value)

    if normalized_method == "native":
        if pad_boundary:
            raise ValueError(
                "Boundary padding requires the marching-cubes extraction path. "
                "Use method='auto' or method='marching_cubes' when pad_boundary=True."
            )
        raise ValueError(
            "Native contour extraction requires a nodal scalar field such as CG1. "
            "Use method='marching_cubes' for DG0 or other non-nodal spaces."
        )

    return _extract_surface_marching_cubes(
        phi=phi,
        level_set_value=level_set_value,
        grid_resolution=grid_resolution,
        pad_boundary=pad_boundary,
        pad_value=pad_value,
        padding_cells=padding_cells,
    )


def export_level_set_surface(
    phi: fem.Function,
    filename: str = "level_set_surface.stl",
    level_set_value: float = 0.0,
    method: str = "auto",
    grid_resolution: int = 80,
    pad_boundary: bool = True,
    pad_value: float = -1.0,
    padding_cells: int = 1,
) -> None:
    r"""
    Export the level-set interface to a surface mesh file.

    The output format is inferred from ``filename``. Common choices are
    ``.stl``, ``.vtp``, ``.ply`` and ``.obj``. When possible, extraction is
    performed on the original finite-element mesh instead of on a resampled
    Cartesian grid.
    """
    surface = extract_level_set_surface(
        phi=phi,
        level_set_value=level_set_value,
        method=method,
        grid_resolution=grid_resolution,
        pad_boundary=pad_boundary,
        pad_value=pad_value,
        padding_cells=padding_cells,
    )
    _save_polydata(surface, filename, phi.function_space.mesh.comm)


def export_stl(
    phi: fem.Function,
    level_set_value: float = 0.0,
    filename: str = "level_set_surface.stl",
    method: str = "auto",
    grid_resolution: int = 80,
    pad_boundary: bool = True,
    pad_value: float = -1.0,
    padding_cells: int = 1,
) -> None:
    r"""
    Export the level-set interface as STL.

    This compatibility wrapper now delegates to
    :func:`export_level_set_surface`, which uses third-party mesh writers
    instead of a hand-written binary STL encoder.
    """
    export_level_set_surface(
        phi=phi,
        filename=filename,
        level_set_value=level_set_value,
        method=method,
        grid_resolution=grid_resolution,
        pad_boundary=pad_boundary,
        pad_value=pad_value,
        padding_cells=padding_cells,
    )


def export_function_mesh(
    func: fem.Function,
    filename: str = "function_mesh.vtu",
    field_name: str | None = None,
) -> None:
    r"""
    Export the original mesh coordinates together with scalar field values.

    This is the right export path when you want the native mesh geometry plus
    the sampled field values, rather than an extracted zero level-set surface.
    For ``CG1`` functions the values are written as point data; for ``DG0``
    functions they are written as cell data.
    """
    msh = func.function_space.mesh
    comm = msh.comm

    if comm.rank != 0:
        return

    name = field_name or func.name or "field"
    mesh_data = _build_meshio_mesh(func, name)
    mesh_data.write(filename)


def _extract_surface_native(
    phi: fem.Function,
    level_set_value: float,
) -> pv.PolyData:
    """Contour the level-set field on the original finite-element mesh."""
    msh = phi.function_space.mesh
    comm = msh.comm

    if comm.size != 1:
        raise NotImplementedError(
            "Native contour export currently supports serial meshes only."
        )

    grid = pv.UnstructuredGrid(*plot.vtk_mesh(msh))
    grid.point_data["phi"] = np.asarray(phi.x.array.real, dtype=float)
    contour = grid.contour(isosurfaces=[level_set_value], scalars="phi")
    return contour.extract_surface().triangulate()


def _extract_surface_marching_cubes(
    phi: fem.Function,
    level_set_value: float,
    grid_resolution: int,
    pad_boundary: bool,
    pad_value: float,
    padding_cells: int,
) -> pv.PolyData:
    """Extract the interface from a background grid using marching cubes."""
    if grid_resolution < 2:
        raise ValueError("grid_resolution must be at least 2.")

    msh = phi.function_space.mesh
    gdim = msh.geometry.dim
    if gdim not in (2, 3):
        raise ValueError(f"Mesh geometric dimension must be 2 or 3, got {gdim}.")

    grid_points, origin, spacing, shape = _build_sampling_grid(
        msh=msh,
        grid_resolution=grid_resolution,
        pad_boundary=pad_boundary,
        padding_cells=padding_cells,
    )
    sampled = _sample_function_on_grid(
        phi=phi,
        points=grid_points,
        outside_value=pad_value if pad_boundary else None,
    )

    if gdim == 3:
        volume = sampled.reshape(shape)
    else:
        volume_xy = sampled.reshape(shape)
        volume = np.stack([volume_xy, volume_xy], axis=-1)

    verts, faces, _, _ = marching_cubes(
        volume=volume,
        level=level_set_value,
        spacing=spacing,
    )
    verts += origin
    if gdim == 2:
        verts[:, 2] = 0.0

    face_stream = np.hstack(
        [np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]
    ).ravel()
    return pv.PolyData(verts, face_stream).triangulate()


def _build_sampling_grid(
    msh,
    grid_resolution: int,
    pad_boundary: bool,
    padding_cells: int,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], tuple[int, ...]]:
    """Create a regular bounding-box grid for fallback sampling."""
    coords = msh.geometry.x
    local_min = coords.min(axis=0)
    local_max = coords.max(axis=0)

    comm = msh.comm
    global_min = np.zeros(3, dtype=float)
    global_max = np.zeros(3, dtype=float)
    comm.Allreduce(local_min, global_min, op=MPI.MIN)
    comm.Allreduce(local_max, global_max, op=MPI.MAX)

    gdim = msh.geometry.dim
    if pad_boundary and padding_cells < 1:
        raise ValueError("padding_cells must be at least 1 when pad_boundary=True.")

    nx = grid_resolution + 1
    ny = grid_resolution + 1
    nz = grid_resolution + 1 if gdim == 3 else 1
    dx = (global_max[0] - global_min[0]) / grid_resolution
    dy = (global_max[1] - global_min[1]) / grid_resolution
    dz = (global_max[2] - global_min[2]) / grid_resolution if gdim == 3 else 0.0

    if pad_boundary:
        global_min = global_min.copy()
        global_max = global_max.copy()
        global_min[0] -= padding_cells * dx
        global_max[0] += padding_cells * dx
        global_min[1] -= padding_cells * dy
        global_max[1] += padding_cells * dy
        nx += 2 * padding_cells
        ny += 2 * padding_cells
        if gdim == 3:
            global_min[2] -= padding_cells * dz
            global_max[2] += padding_cells * dz
            nz += 2 * padding_cells

    x = np.linspace(global_min[0], global_max[0], nx)
    y = np.linspace(global_min[1], global_max[1], ny)

    if gdim == 3:
        z = np.linspace(global_min[2], global_max[2], nz)
        XX, YY, ZZ = np.meshgrid(x, y, z, indexing="ij")
        points = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])
        spacing = (
            x[1] - x[0],
            y[1] - y[0],
            z[1] - z[0],
        )
        shape = (nx, ny, nz)
    else:
        XX, YY = np.meshgrid(x, y, indexing="ij")
        points = np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)])
        spacing = (
            x[1] - x[0],
            y[1] - y[0],
            1.0,
        )
        shape = (nx, ny)

    return points, global_min, spacing, shape


def _sample_function_on_grid(
    phi: fem.Function,
    points: np.ndarray,
    outside_value: float | None = None,
) -> np.ndarray:
    """Sample a FEniCSx function on a list of physical coordinates."""
    from dolfinx.geometry import (
        bb_tree,
        compute_colliding_cells,
        compute_collisions_points,
    )

    msh = phi.function_space.mesh
    tree = bb_tree(msh, msh.topology.dim)
    cell_candidates = compute_collisions_points(tree, points)
    colliding = compute_colliding_cells(msh, cell_candidates, points)

    values = np.full(points.shape[0], np.nan, dtype=float)
    for i in range(points.shape[0]):
        cells_i = colliding.links(i)
        if len(cells_i) == 0:
            continue
        value = phi.eval(points[i : i + 1], cells_i[:1])
        values[i] = float(np.asarray(value).reshape(-1)[0])

    nan_mask = np.isnan(values)
    if nan_mask.any():
        if outside_value is not None:
            values[nan_mask] = outside_value
        else:
            finite_values = values[~nan_mask]
            fill_value = finite_values.max() if finite_values.size else 1.0
            values[nan_mask] = abs(fill_value) + 1.0
    return values


def _build_meshio_mesh(func: fem.Function, field_name: str) -> meshio.Mesh:
    """Build a meshio mesh that carries the scalar field on the native mesh."""
    msh = func.function_space.mesh
    topology, cell_types, geometry = plot.vtk_mesh(msh)
    grid = pv.UnstructuredGrid(topology, cell_types, geometry)

    values = np.asarray(func.x.array.real, dtype=float)
    if is_cg1_space(func.function_space):
        grid.point_data[field_name] = values
    elif is_dg0_space(func.function_space):
        grid.cell_data[field_name] = values
    else:
        raise ValueError(
            "export_function_mesh currently supports CG1 point fields and DG0 cell fields."
        )

    return _pyvista_to_meshio(grid)


def _save_polydata(surface: pv.PolyData, filename: str, comm) -> None:
    """Write PolyData on rank 0 using PyVista or meshio."""
    if comm.rank != 0:
        return

    suffix = Path(filename).suffix.lower()
    if suffix in {".stl", ".vtp", ".ply", ".obj"}:
        surface.save(filename)
        return

    mesh_data = _pyvista_to_meshio(surface)
    mesh_data.write(filename)


def _pyvista_to_meshio(dataset: pv.DataSet) -> meshio.Mesh:
    """Convert a PyVista dataset to ``meshio.Mesh``."""
    points = np.asarray(dataset.points, dtype=float)
    cells: list[tuple[str, np.ndarray]] = []

    for cell_type, cell_array in dataset.cells_dict.items():
        meshio_type = _vtk_to_meshio_cell_type(int(cell_type))
        if meshio_type is None:
            continue
        cells.append((meshio_type, np.asarray(cell_array, dtype=np.int64)))

    point_data = {
        key: np.asarray(value)
        for key, value in dataset.point_data.items()
    }
    cell_data = {
        key: [np.asarray(value)]
        for key, value in dataset.cell_data.items()
    }
    return meshio.Mesh(
        points=points,
        cells=cells,
        point_data=point_data,
        cell_data=cell_data,
    )


def _vtk_to_meshio_cell_type(vtk_cell_type: int) -> str | None:
    """Map VTK cell identifiers used by PyVista to meshio cell names."""
    vtk_to_meshio = {
        1: "vertex",
        3: "line",
        5: "triangle",
        9: "quad",
        10: "tetra",
        12: "hexahedron",
        13: "wedge",
        14: "pyramid",
    }
    return vtk_to_meshio.get(vtk_cell_type)
