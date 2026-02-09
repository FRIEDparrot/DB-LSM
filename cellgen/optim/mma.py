import numpy as np
from dolfinx import fem, mesh
import ufl
from abc import abstractmethod, ABC
from typing import Callable


class MMAProblem(ABC):
    def __init__(self, s0: float=0.1, s: float=0.7):
        assert len(x_min) == len(x_max), "x_min and x_max must have the same length"
        self.m = 0  # number of constraints 
        self.constraints = [] 
        self.constraint_derivatives = []
        self.cons_targets = []
        self.s0 = s0   # moving parameters
        self.s = s
        
    @abstractmethod
    def objective_function(self, x: np.ndarray):
        raise NotImplementedError("Should be implemented by subclass")
    
    @abstractmethod
    def objective_function_derivate(self, x: np.ndarray):
        raise NotImplementedError("Should be implemented by subclass")
    
    def add_constraint(self, f: Callable, df_dx: Callable | None = None, target: float | None = None):
        """
        Add a constraint : 
        
        .. math :: 
            f_{i} (x) \leq  \hat{f}_{i},  i = 1, \ldots, m
            
        where \hat{f}_{i} is target value for constraint i.
        
        in order to compute p and q , we still need 
            \partial f_{i} / \partial x_{j} (x) for every constraint i. 
        """
        self.constraints.append(f)
        self.constraint_derivatives.append(df_dx) 
        self.cons_targets.append(target) 
        self.m += 1 

    def _finite_difference(self, f: Callable, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        grad = np.zeros_like(x, dtype=float)
        for j in range(len(x)):
            x_fwd = x.copy()
            x_bwd = x.copy()
            x_fwd[j] += eps
            x_bwd[j] -= eps
            grad[j] = (f(x_fwd) - f(x_bwd)) / (2 * eps)
        return grad
    
    def _initialize_asymptotes(self, x: np.ndarray):
        """
        Move asymptotes according to current design x.
        """
        span = self.x_max - self.x_min
        self.L = x - span * self.s0
        self.U = x + span * self.s0 
    
    def _update_asymptotes(
        self,
        k: int,
        x_k: np.ndarray,
        x_km1: np.ndarray | None,
        x_km2: np.ndarray | None = None,
    ):
        """
        Update move asymptotes following MMA rules.
        
        This method stabilize the asymptotes movement based on the 
            design variable changes over the last two iterations. 
        """
        if k <= 1 or x_km1 is None or x_km2 is None:
            self._initialize_asymptotes(x_k)
            return
        
        diff1 = x_k - x_km1
        diff2 = x_km1 - x_km2
        opposite_sign = diff1 * diff2 < 0.0

        shrink = self.s
        enlarge = np.sqrt(self.s) if self.s > 0 else 1.0

        self.L[opposite_sign] = x_k[opposite_sign] - shrink * (
            x_km1[opposite_sign] - self.L[opposite_sign]
        )
        self.U[opposite_sign] = x_k[opposite_sign] + shrink * (
            self.U[opposite_sign] - x_km1[opposite_sign]
        )
        self.L[~opposite_sign] = x_k[~opposite_sign] - (
            x_km1[~opposite_sign] - self.L[~opposite_sign]
        ) / enlarge
        self.U[~opposite_sign] = x_k[~opposite_sign] + (
            self.U[~opposite_sign] - x_km1[~opposite_sign]
        ) / enlarge
        
    def _compute_move_limits(self, x: np.ndarray):
        alpha_ = self.L + 0.1 * x
        beta_ = 0.9 * self.U + 0.1 * x
        alpha_ = np.minimum(alpha_, x - 1e-9)
        alpha_ = np.maximum(alpha_, self.L + 1e-12)
        beta_ = np.maximum(beta_, x + 1e-9)
        beta_ = np.minimum(beta_, self.U - 1e-12) 
        a = np.maximum(alpha_, self.x_min)
        b = np.minimum(beta_, self.x_max) 
        return a, b

    def solve_subproblem(
        self,
        k: int,
        x_k: np.ndarray,
        alpha_k: np.ndarray,
        beta_k: np.ndarray,
    ):
        """
        Solve the MMA subproblem at iteration k by dual method. 
        """
        for i in range(self.m):
            fx = self.constraints[i](x_k)  #  f^{(k-1)}_{i} 
            dfdx = self.constraint_derivatives[i](x_k) if self.constraint_derivatives[i] is not None \
                else self._finite_difference(self.constraints[i], x_k)
            p = np.maximum((self.U - x_k) ** 2 * dfdx, 0.0)
            q = np.maximum(-((x_k - self.L) ** 2) * dfdx, 0.0)
            r = fx - np.sum(p_k / (self.U - x_k) + q / (x_k - self.L))
            
            # b_i = f_i - r_i 
            b = self.cons_targets[i] - r 
            fk_x = r_k + np.sum(p_k / (self.U - x_k) + q_k / (x_k - self.L))
            
    def solve(x0: np.ndarray, 
              x_min: np.ndarray, 
              x_max: np.ndarray, 
              max_iter=100, tol=1e-6):
        assert len(x0) == len(x_min) == len(x_max), "x0, x_min, and x_max must have the same length"
        self.x_min = x_min
        self.x_max = x_max
        self.n = len(x_min)  # update the number of design variables 

        self._initialize_asymptotes(x0)
        x_k = x0.copy()
        x_km1 = None 
        x_km2 = None 
        for k in range(max_iter):
            self._update_asymptotes(k, x_k, x_km1, x_km2)   # update L and U 
            alpha_, beta_ = self._compute_move_limits(x_k)  # compute move limits 
            self.solve_subproblem(k, x_k, x_km1, x_km2, alpha_k=alpha_, beta_k=beta_)
            # check convergence
            if np.linalg.norm(x_k - x_km1) < tol:
                break
