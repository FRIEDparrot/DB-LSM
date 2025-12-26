from dataclasses import dataclass
from math import sqrt
from typing import Optional
import numpy as np


@dataclass
class MaterialProperty:
    E: Optional[float] = None      # Young's modulus (Pa)
    nu: Optional[float] = None     # Poisson's ratio
    rho: Optional[float] = None    # Density (kg/m^3)
    lambda_: Optional[float] = None  # Lamé's first parameter (Pa) 
    mu: Optional[float] = None     # Lamé's second parameter: Shear modulus (Pa)

    _TOL: float = 1e-9

    def __post_init__(self) -> None:
        compute_iso_elastic = self._compute_consistent_set()
        self._validate_conflicts(compute_iso_elastic)
        self.E = compute_iso_elastic["E"]
        self.nu = compute_iso_elastic["nu"]
        self.lambda_ = compute_iso_elastic["lambda_"]
        self.mu = compute_iso_elastic["mu"]
        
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
        return {
            "E": self.E,
            "nu": self.nu,
            "lambda_": self.lambda_,
            "mu": self.mu,
        }

    def _compute_consistent_set(self):
        if self.E is not None and self.nu is not None:
            return self._from_E_nu(self.E, self.nu)
        if self.lambda_ is not None and self.mu is not None:
            return self._from_lambda_mu(self.lambda_, self.mu)
        if self.E is not None and self.mu is not None:
            nu = self._nu_from_E_mu(self.E, self.mu)
            return self._from_E_nu(self.E, nu)
        if self.lambda_ is not None and self.nu is not None:
            mu = self._mu_from_lambda_nu(self.lambda_, self.nu)
            return self._from_lambda_mu(self.lambda_, mu)
        if self.mu is not None and self.nu is not None:
            E = self._E_from_mu_nu(self.mu, self.nu)
            return self._from_E_nu(E, self.nu)
        if self.E is not None and self.lambda_ is not None:
            nu = self._nu_from_E_lambda(self.E, self.lambda_)
            return self._from_E_nu(self.E, nu)
        raise ValueError("Insufficient material properties provided; specify at least two.")

    def _validate_conflicts(self, computed):
        for key, value in computed.items():
            given = getattr(self, key)
            if given is not None and not self._is_close(given, value):
                raise ValueError(f"Inconsistent material property for {key}: provided {given}, computed {value}.")

    def _from_E_nu(self, E: float, nu: float):
        lambda_ = self._lambda_from_E_nu(E, nu)
        mu = self._mu_from_E_nu(E, nu)
        return {"E": E, "nu": nu, "lambda_": lambda_, "mu": mu}

    def _from_lambda_mu(self, lambda_: float, mu: float):
        E = self._E_from_lambda_mu(lambda_, mu)
        nu = self._nu_from_lambda_mu(lambda_, mu)
        return {"E": E, "nu": nu, "lambda_": lambda_, "mu": mu}

    @staticmethod
    def _lambda_from_E_nu(E: float, nu: float) -> float:
        return (E * nu) / ((1 + nu) * (1 - 2 * nu))

    @staticmethod
    def _mu_from_E_nu(E: float, nu: float) -> float:
        return E / (2 * (1 + nu))

    @staticmethod
    def _E_from_lambda_mu(lambda_: float, mu: float) -> float:
        return (mu * (3 * lambda_ + 2 * mu)) / (lambda_ + mu)

    @staticmethod
    def _nu_from_lambda_mu(lambda_: float, mu: float) -> float:
        return lambda_ / (2 * (lambda_ + mu))

    @staticmethod
    def _nu_from_E_mu(E: float, mu: float) -> float:
        return E / (2 * mu) - 1

    @staticmethod
    def _mu_from_lambda_nu(lambda_: float, nu: float) -> float:
        return lambda_ * (1 - 2 * nu) / (2 * nu)

    @staticmethod
    def _E_from_mu_nu(mu: float, nu: float) -> float:
        return 2 * mu * (1 + nu)

    @staticmethod
    def _lambda_from_mu_nu(mu: float, nu: float) -> float:
        return 2 * mu * nu / (1 - 2 * nu)

    def _nu_from_E_lambda(self, E: float, lambda_: float) -> float:
        a = -2 * lambda_
        b = -lambda_ - E
        c = lambda_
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
