import numpy as np
from .comm2d import circle
from .comm3d import sphere
from ..utils.region import Region
from typing import Any

"""
Note: This file will be removed in the future, and the hole-digging functionality will be integrated into the main SDF functions.
"""

def dig_holes_2d(x, sdf, hole_centers, hole_radii) -> np.ndarray:
    r"""
    Dig holes into a beam SDF. 
    
    holes should never extend outside the original SDF.
    """
    if len(hole_centers) == 0:
        return sdf(x)
    
    # Compute SDF to each hole (negative inside hole, positive outside)
    hole_terms = []
    for c, r in zip(hole_centers, hole_radii):
        hole_terms.append(circle(x, c, r))
    hole_terms = np.stack(hole_terms, axis=0)
    sdf_holes_union = np.min(hole_terms, axis=0)
    return np.maximum(sdf, -sdf_holes_union)

def dig_holes_3d(x, sdf, hole_centers, hole_radii) -> np.ndarray:
    r"""
    Dig holes into a beam SDF. 
    
    holes should never extend outside the original SDF.
    """
    if len(hole_centers) == 0:
        return sdf(x)
    
    # Compute SDF to each hole (negative inside hole, positive outside)
    hole_terms = []
    for c, r in zip(hole_centers, hole_radii):
        hole_terms.append(sphere(x, c, r))
    hole_terms = np.stack(hole_terms, axis=0)
    sdf_holes_union = np.min(hole_terms, axis=0)
    return np.maximum(sdf, -sdf_holes_union)


def place_holes_grid(region: Region, x_holes, y_holes, z_holes=None, radius=None, margin=0.05):
    """
    Place holes on a uniform grid inside the region.
    - region: Domain (2D or 3D)
    - x_holes, y_holes: counts along x and y
    - z_holes: count along z (required for 3D, omitted for 2D)
    - radius: if None, set to 20% of the minimum spacing
    - margin: clearance from region boundary
    Returns: centers (N, dim), radii (N,)
    """
    if region.dim == 2:
        if z_holes is not None:
            raise ValueError("z_holes should be omitted for 2D regions.")
        cx, cy = region.center
        hx, hy = region.dx / 2, region.dy / 2
        if margin >= hx or margin >= hy:
            raise ValueError("margin too large for the 2D region.")
        xs = np.linspace(cx - hx + margin, cx + hx - margin, x_holes)
        ys = np.linspace(cy - hy + margin, cy + hy - margin, y_holes)
        X, Y = np.meshgrid(xs, ys, indexing="xy")
        centers = np.stack([X.ravel(), Y.ravel()], axis=-1)
        spacing = [
            xs[1] - xs[0] if x_holes > 1 else (region.dx - 2 * margin),
            ys[1] - ys[0] if y_holes > 1 else (region.dy - 2 * margin),
        ]
    else:
        if z_holes is None:
            raise ValueError("z_holes must be provided for 3D regions.")
        cx, cy, cz = region.center
        hx, hy, hz = region.dx / 2, region.dy / 2, region.dz / 2
        if margin >= hx or margin >= hy or margin >= hz:
            raise ValueError("margin too large for the 3D region.")
        xs = np.linspace(cx - hx + margin, cx + hx - margin, x_holes)
        ys = np.linspace(cy - hy + margin, cy + hy - margin, y_holes)
        zs = np.linspace(cz - hz + margin, cz + hz - margin, z_holes)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        centers = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
        spacing = [
            xs[1] - xs[0] if x_holes > 1 else (region.dx - 2 * margin),
            ys[1] - ys[0] if y_holes > 1 else (region.dy - 2 * margin),
            zs[1] - zs[0] if z_holes > 1 else (region.dz - 2 * margin),
        ]
    if any(s <= 0 for s in spacing):
        raise ValueError("Non-positive spacing computed; check holes count or margin.")
    if radius is None:
        radius = 0.2 * min(spacing)
    radii = np.full(len(centers), radius)
    return centers, radii


def place_holes_spacing(region: Region, spacing, radius=None, margin=0.05):
    """
    Place holes on a grid derived from desired spacing inside the region.
    - target_spacing: scalar or sequence of length = dim
    - radius: if None, set to 20% of the minimum spacing
    - margin: clearance from region boundary
    """
    if np.isscalar(spacing):
        spacing_vals = [float(spacing)] * region.dim
    else:
        if len(spacing) != region.dim:
            raise ValueError(f"target_spacing must have length {region.dim}")
        spacing_vals = [float(s) for s in spacing]

    widths = [region.dx - 2 * margin, region.dy - 2 * margin]
    if region.dim == 3:
        widths.append(region.dz - 2 * margin)
    if any(w <= 0 for w in widths):
        max_margin = min(region.dx, region.dy) / 2 if region.dim == 2 else min(region.dx, region.dy, region.dz) / 2 
        raise ValueError(f"margin too large for the region. Max margin is: {max_margin}")
        
    x_holes = max(1, int(np.floor(widths[0] / spacing_vals[0])))
    y_holes = max(1, int(np.floor(widths[1] / spacing_vals[1])))
    if region.dim == 2:
        return place_holes_grid(region, x_holes, y_holes, radius=radius, margin=margin)

    z_holes = max(1, int(np.floor(widths[2] / spacing_vals[2])))
    return place_holes_grid(region, x_holes, y_holes, z_holes=z_holes, radius=radius, margin=margin)
