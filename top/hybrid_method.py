import ufl
from dolfinx import fem, mesh

from nullspace_optimizer import nlspace_solve, Optimizable
from cellgen.top.lsm_density import level_set_to_density, density_to_level_set

"""
Topology optimization using Level-set method with density-based updating 
    strategy for better hole searching and faster convergence.

We use the research though similar to the topCut implement
    see https://doi.org/10.1007/s00158-020-02527-1 
"""

def initialize_density(msh, vol_frac):
    """
    Initialize the density field with a given volume fraction.
    We can use a simple uniform distribution or a more sophisticated method.
    """
    return ufl.Constant(vol_frac)

class LevelSetProblemWithDensity:
    def __init__(self, msh, vol_frac=0.4):
        self.msh = msh
        self.vol_frac = vol_frac
        self.V_phi = fem.FunctionSpace(msh, ("CG", 1))  # Level-set function space
        self.V_rho = fem.FunctionSpace(msh, ("DG", 0))  # Density function space

        # Initialize level-set and density fields
        self.phi = fem.Function(self.V_phi)
        self.rho = fem.Function(self.V_rho)

        # Initialize density with the given volume fraction
        self.rho.interpolate(initialize_density(msh, vol_frac))

