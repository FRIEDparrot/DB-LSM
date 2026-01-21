from scipy.ndimage import distance_transform_edt
import numpy as np 
from cellgen.sdf import (
    circle, blend_sdf, min_blend_diameter
)
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pyvista as pv 

# Grid
n = 20
L = 10.0
x = np.linspace(-L, L, n)
y = np.linspace(-L, L, n)
X, Y = np.meshgrid(x, y)
coords = np.stack([X.flatten(), Y.flatten()], axis=-1)

def create_first_sdf(radius=8):
    sdf1 = circle(coords, (0.0, 0.0), radius=radius)
    return sdf1.reshape(n, n)

def create_second_sdf(width=8): 
    pixel = np.zeros((n, n))     
    pixel[0: width, 0: width] = 1
    pixel[n - width: n, 0: width] = 1
    pixel[0: width, n - width: n] = 1
    pixel[n - width: n, n - width: n] = 1 
    
    sdf2 = distance_transform_edt(1 - pixel) - distance_transform_edt(pixel)
    return sdf2.reshape(n, n) 


sdf1 = create_first_sdf(radius=3)
sdf2 = create_second_sdf(width=4)


# -----------------------------
# Blend volume Φ(x,y,t)
# -----------------------------
nt = 30
t_vals = np.linspace(0.0, 1.0, nt)

phi_3d = np.zeros((n, n, nt))

for i, t in enumerate(t_vals):
    phi_3d[:, :, i] = blend_sdf(sdf1, sdf2, t)  

# -----------------------------
# PyVista grid
# -----------------------------
grid = pv.ImageData()

# Set dimensions:  (n_x, n_y, n_z) where n_z is the time dimension
grid.dimensions = (n, n, nt)

# Set origin to (0, 0, 0) for better visualization
grid.origin = (0.0, 0.0, 0.0)

# Set spacing to map the grid to approximately (0,0,0) to (1,1,1)
grid.spacing = (
    1.0 / (n - 1),
    1.0 / (n - 1),
    1.0 / (nt - 1)
)

# Assign the SDF data (flatten in Fortran order to match grid layout)
grid.point_data["phi"] = phi_3d. flatten(order="F")

# Extract Φ = 0 surface
surface = grid.contour([0.0], scalars="phi")

# -----------------------------
# Plot
# -----------------------------
plotter = pv. Plotter()
plotter.add_mesh(surface, color="orange", opacity=0.8, show_edges=False)
plotter.add_axes()
plotter.add_bounding_box()
plotter.camera_position = 'iso'
plotter.show()
