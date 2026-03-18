from typing import Protocol
from dolfinx import fem
from abc import abstractmethod


class DensityDisplacementInterface(Protocol):
    """
    Protocol with "compute_displacement" method
        takes mu and lambda as input and returns the displacement field.
    """
    @abstractmethod
    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        """
        Compute the displacement field based on the current density field
        :return:
        """
        ...

