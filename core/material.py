from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class MaterialProperty:
    E: Optional[float] = None      # Young's modulus (Pa)
    nu: Optional[float] = None     # Poisson's ratio
    rho: Optional[float] = None    # Density (kg/m^3)
    lambda_: Optional[float] = None  # Lamé's first parameter (Pa) 
    mu: Optional[float] = None     # Lamé's second parameter: Shear modulus (Pa)
    
    @property
    def elasticity_tensor(self) -> np.ndarray:
        """Compute the elasticity tensor for isotropic materials."""
        elastic_props = self.get_elastic_properties()
        mu = elastic_props["mu"]
        lambda_ = elastic_props["lambda_"]
        
        C11 = lambda_ + 2 * mu
        C12 = lambda_
        C44 = mu
        C = np.array([
            [C11, C12, C12, 0, 0, 0],
            [C12, C11, C12, 0, 0, 0],
            [C12, C12, C11, 0, 0, 0],
            [0, 0, 0, C44, 0, 0],
            [0, 0, 0, 0, C44, 0],
            [0, 0, 0, 0, 0, C44],
        ])
        return C 

    def get_elastic_properties(self):
        """Return a dictionary of elastic properties."""
        if self.E is not None and self.nu is not None: 
            # calculate lambda and mu from E and nu 
            self.lambda_ = (self.E * self.nu) / ((1 + self.nu) * (1 - 2 * self.nu))
            self.mu = self.E / (2 * (1 + self.nu))
        elif self.lambda_ is not None and self.mu is not None: 
            """
            Calculate E and nu from lambda and mu 
            """            
            self.E = (self.mu * (3 * self.lambda_ + 2 * self.mu)) / (self.lambda_ + self.mu)
            self.nu = self.lambda_ / (2 * (self.lambda_ + self.mu))
        else:
            raise ValueError("Insufficient material properties provided.")
        
        return {
            "E": self.E,
            "nu": self.nu,
            "lambda_": self.lambda_,
            "mu": self.mu,
        }
