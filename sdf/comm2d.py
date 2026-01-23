from abc import ABC, abstractmethod
import numpy as np

"""
example code for visualization:
n = 20
L = 10.0
x = np.linspace(-L, L, n)
y = np.linspace(-L, L, n)
X, Y = np.meshgrid(x, y) 

coords = np.stack([X.flatten(), Y.flatten()], axis=-1)
# Base SDFs (intentionally non-overlapping initially)
sdf1 = circle(coords, center=(0.0, 0.0), radius=3.0).reshape(n, n) 
plt.imshow(sdf1)
plt.show() 
"""

def rectangle_cornor(x, corner: np.ndarray=[0.0, 0.0], size: np.ndarray=[1.0, 1.0]):
    r"""
    Signed Euclidean distance function for the rectangle
    """
    cornor = np.asarray(corner)
    size = np.asarray(size)
    center = corner + size / 2
    return rectangle_center(x, center=center, size=size)
    
def rectangle_center(x, center: np.ndarray=[0.0, 0.0], size: np.ndarray=[1.0, 1.0]):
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

def circle(x, center=(0.0, 0.0), radius=1.0):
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

