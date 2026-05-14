from dataclasses import dataclass
from math import sqrt
from typing import Optional
import numpy as np


@dataclass
class MaterialProperty:
    """
    Class to represent isotropic material properties and compute derived elastic constants.
    
    Attributes:
        E (float, optional): Young's modulus (Pa).
        nu (float, optional): Poisson's ratio.
        rho (float, optional): Density (kg/m^3).
        lmbda (float, optional): Lamé's first parameter (Pa).
        mu (float, optional): Lamé's second parameter: Shear modulus (Pa).
    
    We can initialize with any two of the following properties: E, nu | lmbda, mu.
        and then get the others computed properties directly.
    """
    name: Optional[str] = None     # Material name
    E: Optional[float] = None      # Young's modulus (Pa)
    nu: Optional[float] = None     # Poisson's ratio
    rho: Optional[float] = None    # Density (kg/m^3)
    lmbda: Optional[float] = None  # Lamé's first parameter (Pa) 
    mu: Optional[float] = None     # Lamé's second parameter: Shear modulus (Pa)

    _TOL: float = 1e-9

    def __post_init__(self) -> None:
        compute_iso_elastic = self._compute_consistent_set()
        self._validate_conflicts(compute_iso_elastic)
        self.E = compute_iso_elastic["E"]
        self.nu = compute_iso_elastic["nu"]
        self.lmbda = compute_iso_elastic["lmbda"]
        self.mu = compute_iso_elastic["mu"]
        
    @property
    def elasticity_tensor_viogt(self) -> np.ndarray:
        """Compute the elasticity tensor for isotropic materials."""
        mu, lmbda = self.mu, self.lmbda
        C11 = lmbda + 2 * mu
        C12 = lmbda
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
    
    @property
    def elasticity_tensor_c4(self) -> np.ndarray:
        """Compute the elasticity tensor in C44 notation for isotropic materials."""
        elastic_props = self.get_elastic_properties()
        mu, lmbda = elastic_props["mu"], elastic_props["lmbda"]

        C11 = lmbda + 2 * mu
        C12 = lmbda
        C44 = mu
        C = np.array([
            [C11, C12, C12, C44, 0, 0],
            [C12, C11, C12, 0, C44, 0],
            [C12, C12, C11, 0, 0, C44],
            [C44, 0, 0, (C11 - C12) / 2, 0, 0],
            [0, C44, 0, 0, (C11 - C12) / 2, 0],
            [0, 0, C44, 0, 0, (C11 - C12) / 2],
        ])
        
        voigt_to_c4 = np.array([
            [0,0],
            [0,1],
            [0,2],
            [1,1],
            [2,2],
            [1,2],
        ])
        
        C_c4 = np.zeros((3,3,3,3))
        for i in range(6):
            for j in range(6):
                C_c4[voigt_to_c4[i][0], voigt_to_c4[i][1], voigt_to_c4[j][0], voigt_to_c4[j][1]] = C[i,j]
        return C_c4
    
    @property
    def stiffness_matrix(self) -> np.ndarray:
        r"""
        K_e = \int_{\Omega_{e}}  B^{T} C B d \Omega = \lambda \int_{\Omega_{e}}  B^{T} (I\otimes I) B d \Omega  + 2 \mu  \int B^{T} I_{s} B d \Omega 
        
        where B is the strain-displacement matrix and C is the elasticity tensor.
        """
        return None
    
    def _compute_consistent_set(self):
        if self.E is not None and self.nu is not None:
            return self._from_E_nu(self.E, self.nu)
        if self.lmbda is not None and self.mu is not None:
            return self._from_lambda_mu(self.lmbda, self.mu)
        if self.E is not None and self.mu is not None:
            nu = self._nu_from_E_mu(self.E, self.mu)
            return self._from_E_nu(self.E, nu)
        if self.lmbda is not None and self.nu is not None:
            mu = self._mu_from_lambda_nu(self.lmbda, self.nu)
            return self._from_lambda_mu(self.lmbda, mu)
        if self.mu is not None and self.nu is not None:
            E = self._E_from_mu_nu(self.mu, self.nu)
            return self._from_E_nu(E, self.nu)
        if self.E is not None and self.lmbda is not None:
            nu = self._nu_from_E_lambda(self.E, self.lmbda)
            return self._from_E_nu(self.E, nu)
        raise ValueError("Insufficient material properties provided; specify at least two.")

    def _validate_conflicts(self, computed):
        for key, value in computed.items():
            given = getattr(self, key)
            if given is not None and not self._is_close(given, value):
                raise ValueError(f"Inconsistent material property for {key}: provided {given}, computed {value}.")

    def _from_E_nu(self, E: float, nu: float):
        lmbda = self._lambda_from_E_nu(E, nu)
        mu = self._mu_from_E_nu(E, nu)
        return {"E": E, "nu": nu, "lmbda": lmbda, "mu": mu}

    def _from_lambda_mu(self, lmbda: float, mu: float):
        E = self._E_from_lambda_mu(lmbda, mu)
        nu = self._nu_from_lambda_mu(lmbda, mu)
        return {"E": E, "nu": nu, "lmbda": lmbda, "mu": mu}

    # NOTE : In 2D this corresponds to the usual plane strain reduction, not plane stress
    # This is cuz the u_z = 0
    @staticmethod
    def _lambda_from_E_nu(E: float, nu: float) -> float:
        return (E * nu) / ((1 + nu) * (1 - 2 * nu))

    @staticmethod
    def _mu_from_E_nu(E: float, nu: float) -> float:
        return E / (2 * (1 + nu))

    @staticmethod
    def _E_from_lambda_mu(lmbda: float, mu: float) -> float:
        return (mu * (3 * lmbda + 2 * mu)) / (lmbda + mu)

    @staticmethod
    def _nu_from_lambda_mu(lmbda: float, mu: float) -> float:
        return lmbda / (2 * (lmbda + mu))

    @staticmethod
    def _nu_from_E_mu(E: float, mu: float) -> float:
        return E / (2 * mu) - 1

    @staticmethod
    def _mu_from_lambda_nu(lmbda: float, nu: float) -> float:
        return lmbda * (1 - 2 * nu) / (2 * nu)

    @staticmethod
    def _E_from_mu_nu(mu: float, nu: float) -> float:
        return 2 * mu * (1 + nu)

    @staticmethod
    def _lambda_from_mu_nu(mu: float, nu: float) -> float:
        return 2 * mu * nu / (1 - 2 * nu)

    def _nu_from_E_lambda(self, E: float, lmbda: float) -> float:
        a = -2 * lmbda
        b = -lmbda - E
        c = lmbda
        discriminant = b * b - 4 * a * c
        if discriminant < 0:
            raise ValueError("No real solution for nu from provided E and lambda_.")
        sqrt_disc = sqrt(discriminant)
        candidates = [
            (-b + sqrt_disc) / (2 * a),
            (-b - sqrt_disc) / (2 * a),
        ]
        for candidate in candidates:
            if -1 < candidate < 0.5:
                return candidate
        raise ValueError("No physically valid nu found for provided E and lambda_.")

    def _is_close(self, a: float, b: float) -> bool:
        return abs(a - b) <= self._TOL * max(1.0, abs(a), abs(b))
