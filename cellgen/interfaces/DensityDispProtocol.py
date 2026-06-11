import numpy as np
from typing import Protocol
from dolfinx import fem, mesh
from abc import abstractmethod

from cellgen import MaterialProperty


class DensityDisplacementInterface(Protocol):
    """
    Protocol with "compute_displacement" method
        takes mu and lambda as input and returns the displacement field.
    """
    mat: MaterialProperty
    msh: mesh.Mesh
    design_mask: np.ndarray
    @abstractmethod
    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        """
        Compute the displacement field based on the current density field
        :return:
        """
        ...

