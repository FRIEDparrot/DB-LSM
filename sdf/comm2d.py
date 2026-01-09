from abc import ABC, abstractmethod
import numpy as np



def rectangle_cornor(x, corner: np.ndarray, size: np.ndarray):
    r"""
    Signed Euclidean distance function for the rectangle
    """
    cx, cy = corner
    w, h = size
    x_arr = np.asarray(x)
    if x_arr.ndim == 1:
        qx = x_arr[0] - cx - w
        qy = x_arr[1] - cy - h
    else:
        qx = x_arr[:, 0] - cx - w
        qy = x_arr[:, 1] - cy - h 
    # Outside distance (Euclidean)
    outside = np.sqrt(np.maximum(qx, 0.0)**2 + np.maximum(qy, 0.0)**2)
    # Inside distance (negative)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside
    
def rectangle_center(x, center: np.ndarray, size: np.ndarray):
    r"""
    Signed Euclidean distance function for the rectangle
    Negative inside, positive outside.
    """
    cx, cy = np.asarray(center)
    w, h = np.asarray(size)
    x_arr = np.asarray(x)
    if x_arr.ndim == 1:
        qx = np.abs(x_arr[0] - cx) - w / 2
        qy = np.abs(x_arr[1] - cy) - h / 2
    else:
        qx = np.abs(x_arr[:, 0] - cx) - w / 2 
        qy = np.abs(x_arr[:, 1] - cy) - h / 2
    # Outside distance
    outside = np.sqrt(np.maximum(qx, 0.0)**2 + np.maximum(qy, 0.0)**2)
    
    # Inside distance
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    
    return outside + inside

def circle(x, center, radius):
    r"""
    Signed distance to a circle (negative inside).
    """
    x_arr = np.asarray(x)
    if x_arr.ndim == 1:
        dx = x_arr[0] - center[0]
        dy = x_arr[1] - center[1]
    else:
        dx = x_arr[:, 0] - center[0]
        dy = x_arr[:, 1] - center[1]
    return np.sqrt(dx*dx + dy*dy) - radius

def square_center(x, center, edge: float):
    r"""
    Signed distance to a square of edge length `edge` given its center.
    """
    size = np.asarray([edge, edge])
    return rectangle_center(x, center=center, size=size)