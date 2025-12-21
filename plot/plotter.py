import pyvista as pv
import numpy as np
from cellgen.utils.domain import Domain

"""
Plotter for the implicit body and surface extraction using PyVista.
"""

class ImplicitPlotter:
    def __init__(self, resolution, domain=None):
        """
        Initialize the plotter.

        :param resolution: Number of grid points in each dimension
        :param domain: Domain object or tuple defining spatial bounds
        """
        if domain is None:
            self.domain = Domain()
        elif isinstance(domain, Domain):
            self.domain = domain
        else:
            self.domain = Domain(domain)
        self.resolution = resolution

    def create_grid(self):
        x, y, z = self.domain.linspace(self.resolution)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        # construct the grid object (automatically set dimension = (res, res, res))
        return pv.StructuredGrid(X, Y, Z)
    
    def plot(self, data, name='implicit_function', smooth_iter=0):
        grid = self.create_grid()
        grid.point_data[name] = data.flatten(order='F')
        # Threshold to extract solid region (where implicit function <= 0)
        # invert=True means keep values <= threshold (i.e., the inside/solid)
        solid = grid.threshold(value=0.0, scalars=name, invert=True)
        surface = solid.extract_surface()
        smoothed_surface = surface.smooth_taubin(n_iter=smooth_iter, pass_band=0.05)
        plotter = pv.Plotter()
        plotter.add_mesh(smoothed_surface, color='lightblue', show_edges=True)
        plotter.add_axes()
        plotter.show()
