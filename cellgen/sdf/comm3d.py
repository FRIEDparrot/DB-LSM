import numpy as np


def box_corner(x, corner: np.ndarray, size: np.ndarray):
    r"""
    Signed distance to an axis-aligned box given its lower corner and full size (w, h, d).
    Negative inside, positive outside.
    """
    corner = np.asarray(corner)
    size = np.asarray(size)
    assert corner.shape == (3,) and size.shape == (3,), "corner/size must be length-3."
    x_arr = np.asarray(x)
    if x_arr.ndim == 1:
        qx = x_arr[0] - corner[0] - size[0]
        qy = x_arr[1] - corner[1] - size[1]
        qz = x_arr[2] - corner[2] - size[2]
    else:
        qx = x_arr[:, 0] - corner[0] - size[0]
        qy = x_arr[:, 1] - corner[1] - size[1]
        qz = x_arr[:, 2] - corner[2] - size[2]
    outside = np.sqrt(np.maximum(qx, 0.0)**2 + np.maximum(qy, 0.0)**2 + np.maximum(qz, 0.0)**2)
    inside = np.minimum(np.maximum.reduce([qx, qy, qz]), 0.0)
    return outside + inside

def box_center(x, center: np.ndarray, size: np.ndarray):
    r"""
    Signed distance to an axis-aligned box given its center and full size (w, h, d).
    Negative inside, positive outside.
    """
    center = np.asarray(center)
    size = np.asarray(size)
    assert center.shape == (3,) and size.shape == (3,), "center/size must be length-3."
    x_arr = np.asarray(x)
    if x_arr.ndim == 1:
        qx = np.abs(x_arr[0] - center[0]) - size[0] / 2
        qy = np.abs(x_arr[1] - center[1]) - size[1] / 2
        qz = np.abs(x_arr[2] - center[2]) - size[2] / 2
    else:
        qx = np.abs(x_arr[:, 0] - center[0]) - size[0] / 2
        qy = np.abs(x_arr[:, 1] - center[1]) - size[1] / 2
        qz = np.abs(x_arr[:, 2] - center[2]) - size[2] / 2
    outside = np.sqrt(np.maximum(qx, 0.0)**2 + np.maximum(qy, 0.0)**2 + np.maximum(qz, 0.0)**2)
    inside = np.minimum(np.maximum.reduce([qx, qy, qz]), 0.0)
    return outside + inside

def cube(x, center: np.ndarray, edge: float):
    r"""Convenience wrapper for a cube of edge length `edge`."""
    size = np.array([edge, edge, edge])
    return box_center(x, center=center, size=size)

def sphere(x, center: np.ndarray, radius: float):
    r"""Signed distance to a sphere (negative inside)."""
    center = np.asarray(center)
    x_arr = np.asarray(x)
    if x_arr.ndim == 1:
        dx = x_arr[0] - center[0]
        dy = x_arr[1] - center[1]
        dz = x_arr[2] - center[2]
    else:
        dx = x_arr[:, 0] - center[0]
        dy = x_arr[:, 1] - center[1]
        dz = x_arr[:, 2] - center[2]
    return np.sqrt(dx*dx + dy*dy + dz*dz) - radius
