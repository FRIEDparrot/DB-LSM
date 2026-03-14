import ufl
from dolfinx import fem, mesh
import numpy as np

from nullspace_optimizer import nlspace_solve, EuclideanOptimizable
from cellgen.top.lsm_density import level_set_to_density, density_to_level_set
from cellgen.filters import ProjectionFilter, DistanceBasedFilter
from cellgen.optim import optimization_criteria
from cellgen.sdf import reinitialize_level_set
from cellgen.utils import min_mesh_size

"""
Topology optimization using Level-set method with density-based updating 
    strategy for better hole searching and faster convergence.

We use the research though similar to the topCut implement
    see https://doi.org/10.1007/s00158-020-02527-1 
"""

def normalize_levelset(
    phi,
    h_min:float,
    factor:float=5.0,
):
    """
    Normalize the level-set function to be in the range of (-1, 1)
        for better density mapping.

    :param phi:
    :param h_min:
    :param factor:
    :return:
    """
    # reinitialize the level-set function to be a signed distance function
    phi_reinit = reinitialize_level_set(phi)
    phi_array = phi_reinit.x.array / (h_min * factor)
    phi_reinit.x.array[:] = np.clip(phi_array, -1.0, 1.0)
    phi_reinit.x.scatter_forward()
    return phi_reinit

class DensityLevelSetOptimProblem:
    def __init__(self, msh, V_phi, phi0, vol_frac=0.4, penalty=3.0):
        """
        Level set optimization with density-based strategy.

        :param msh:
        :param phi0:
        :param vol_frac:
        :param penalty:
        """
        rho_min = 1e-3
        rho_max = 1.0
        self.msh = msh
        self.vol_frac = vol_frac
        self.h_min = min_mesh_size(msh)
        self.phi = normalize_levelset(phi0, h_min=self.h_min, factor=5.0)
        self.V0 = fem.FunctionSpace(msh, ("DG", 0))
        self.rho = level_set_to_density(
            self.phi, V_rho=self.V0, rho_min=rho_min, rho_max=rho_max, vol_frac=vol_frac
        )
        self.penalty = penalty

    def update_density(self):
        """
        Update the level-set function based on the  density field
        :return:
        """


