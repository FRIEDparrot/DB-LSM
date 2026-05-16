from dolfinx import fem, mesh, io
import numpy as np
from mpi4py import MPI
from scipy.interpolate import RegularGridInterpolator

from cellgen.cells.strut_cell import StrutCell, capsule_strut_sdf
from cellgen.cells.base_cell import CellSectionType
from cellgen.utils import Region, transform_region_points


def _map_cell_to_region(cell: StrutCell, target_region: Region) -> StrutCell:
    """Create a region-mapped cell so SDF sampling is performed directly in ``target_region``."""
    mapped_points = transform_region_points(cell.points, region1=cell.region, region2=target_region)
    return StrutCell(region=target_region, points=mapped_points, grid=cell.grid.copy())


def build_cell_density(cell: StrutCell, V0: fem.FunctionSpace, dst_region: Region, resolution=(32, 32),
                       diameter=0.1):
    target_cell = _map_cell_to_region(cell, dst_region)

    rho_fn = fem.Function(V0, name="density")
    rho_fn.x.array[:] = 0.0
    dias = np.ones(target_cell.grid.shape[0]) * diameter
    # density: element-centred (nx, ny), indexing="ij"  →  DG0
    rho, coords_rho = target_cell.to_binary(
        section=CellSectionType.CIRCLE, diameter=dias, resolution=resolution,
    )
    c = V0.tabulate_dof_coordinates()[:, :target_cell.dim]
    inside = (
            (c[:, 0] >= dst_region.xmin) & (c[:, 0] <= dst_region.xmax) &
            (c[:, 1] >= dst_region.ymin) & (c[:, 1] <= dst_region.ymax)
    )
    if np.any(inside):
        if target_cell.dim == 2:
            x_coords = coords_rho[:, 0, 0]
            y_coords = coords_rho[0, :, 1]
            interpolator = RegularGridInterpolator(
                (x_coords, y_coords), rho, bounds_error=False, fill_value=0.0
            )
        else:
            x_coords = coords_rho[:, 0, 0, 0]
            y_coords = coords_rho[0, :, 0, 1]
            z_coords = coords_rho[0, 0, :, 2]
            interpolator = RegularGridInterpolator(
                (x_coords, y_coords, z_coords), rho, bounds_error=False, fill_value=0.0
            )
        rho_fn.x.array[inside] = interpolator(c[inside])
    return rho_fn

def build_strut_levelset(cell: StrutCell, V1: fem.FunctionSpace, region: Region, diameter=0.1):
    """
    Place a strut cell in the given region and build the level-set function for the strut geometry.
    :param cell:
    :param V1:
    :param region:
    :param diameter:
    :return:
    """
    target_cell = _map_cell_to_region(cell, region)

    n = V1.tabulate_dof_coordinates()[:, :target_cell.dim]
    dias = np.ones(target_cell.grid.shape[0]) * diameter

    sdf = np.full(n.shape[0], np.inf, dtype=float)
    for idx, (i, j) in enumerate(target_cell.grid):
        radius = float(dias[idx]) / 2.0
        sdf_strut = capsule_strut_sdf(
            n,
            target_cell.points[i].astype(float),
            target_cell.points[j].astype(float),
            radius,
        )
        sdf = np.minimum(sdf, sdf_strut)

    phi_fn = fem.Function(V1, name="level_set")
    phi_fn.x.array[:] = np.clip(-sdf, -1.0, 1.0)
    phi_fn.x.scatter_forward()
    return phi_fn

def build_strut_density(cell: StrutCell, V0: fem.FunctionSpace, region: Region, diameter=0.1):
    """
    Place a strut cell in the given region and build the density function for the strut geometry.
    :param cell:
    :param V0:
    :param region:
    :param diameter:
    :return:
    """
    target_cell = _map_cell_to_region(cell, region)

    rho_fn = fem.Function(V0, name="density")
    rho_fn.x.array[:] = 0.0

    dias = np.ones(target_cell.grid.shape[0]) * diameter
    c = V0.tabulate_dof_coordinates()[:, :target_cell.dim]
    sdf = np.full(c.shape[0], np.inf, dtype=float)
    for idx, (i, j) in enumerate(target_cell.grid):
        radius = float(dias[idx]) / 2.0
        sdf_center = capsule_strut_sdf(
            c,
            target_cell.points[i].astype(float),
            target_cell.points[j].astype(float),
            radius,
        )
        sdf = np.minimum(sdf, sdf_center)
    rho_cell = (sdf <= 0).astype(float)
    rho_fn.x.array[:] = rho_cell
    return rho_fn

def write_strut_lsf(
        cell: StrutCell,
        out_path: str,
        resolution=(32, 32),
        diameter=0.1,
        section: CellSectionType = CellSectionType.CIRCLE,
):
    """Write the strut-cell level-set field to a standalone mesh in ``cell.region``."""
    if isinstance(resolution, int):
        resolution = (resolution,) * cell.dim
    else:
        resolution = tuple(resolution)
    if len(resolution) != cell.dim:
        raise ValueError(f"resolution length should match cell.dim, got {len(resolution)} and {cell.dim}")

    region = cell.region
    if cell.dim == 2:
        msh = mesh.create_rectangle(
            MPI.COMM_WORLD,
            [[region.xmin, region.ymin], [region.xmax, region.ymax]],
            list(resolution),
            cell_type=mesh.CellType.quadrilateral,
        )
    elif cell.dim == 3:
        msh = mesh.create_box(
            MPI.COMM_WORLD,
            [[region.xmin, region.ymin, region.zmin], [region.xmax, region.ymax, region.zmax]],
            list(resolution),
            cell_type=mesh.CellType.hexahedron,
        )
    else:
        raise ValueError(f"Unsupported cell dimension: {cell.dim}")

    V1 = fem.functionspace(msh, ("CG", 1))
    phi_fn = fem.Function(V1, name="level_set_direct")
    phi_fn.x.array[:] = -1.0

    dias = np.ones(cell.grid.shape[0]) * diameter
    phi, coords_phi = cell.to_lsf(
        section=section, diameter=dias, resolution=resolution,
    )

    n = V1.tabulate_dof_coordinates()[:, :cell.dim]
    if cell.dim == 2:
        x_coords = coords_phi[:, 0, 0]
        y_coords = coords_phi[0, :, 1]
        interpolator = RegularGridInterpolator(
            (x_coords, y_coords), phi, bounds_error=False, fill_value=-1.0
        )
    else:
        x_coords = coords_phi[:, 0, 0, 0]
        y_coords = coords_phi[0, :, 0, 1]
        z_coords = coords_phi[0, 0, :, 2]
        interpolator = RegularGridInterpolator(
            (x_coords, y_coords, z_coords), phi, bounds_error=False, fill_value=-1.0
        )
    phi_fn.x.array[:] = interpolator(n)

    with io.XDMFFile(MPI.COMM_WORLD, out_path, "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(phi_fn)
    return msh, phi_fn
