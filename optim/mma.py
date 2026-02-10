import numpy as np
from abc import ABC, abstractmethod
from typing import Callable

from cellgen.utils import finite_difference

class MMAProblem(ABC):
    def __init__(
        self,
        x_min: np.ndarray | None = None,
        x_max: np.ndarray | None = None,
        design_mask: np.ndarray | None = None,
        s0: float = 0.5,
        s: float = 0.7,
    ):
        r"""
        Initialize the MMA problem optimizer. 

        Args:
            x_min (np.ndarray | None): Lower bounds for design variables.
            x_max (np.ndarray | None): Upper bounds for design variables.
            design_mask (np.ndarray | None): Mask for design variables (not used in this implementation
            s0 (float): Initial asymptote scaling factor.
            s (float): Asymptote update scaling factor.
        """
        self.m = 0
        self.constraints: list[Callable] = []
        self.cons_targets: list[float | None] = []
        self.s0 = s0
        self.s = s
        self.x_min = None if x_min is None else np.asarray(x_min, dtype=float)
        self.x_max = None if x_max is None else np.asarray(x_max, dtype=float)
        self.n = len(self.x_min) if self.x_min is not None else None
        self.L: np.ndarray | None = None
        self.U: np.ndarray | None = None
        self.alpha_: np.ndarray | None = None
        self.beta_: np.ndarray | None = None
    
    @abstractmethod
    def objective_function(self, x: np.ndarray):
        raise NotImplementedError("Should be implemented by subclass")
    
    def objective_function_derivative(self, x: np.ndarray):
        return finite_difference(self.objective_function, x)
    
    def add_constraint(
        self,
        f: Callable,
        target: float | None = None,
    ):
        """
        Add a constraint f_i(x) <= target.
        """
        self.constraints.append(f)
        self.cons_targets.append(target)
        self.m = self.m + 1
    
    def _initialize_asymptotes(self, x: np.ndarray):
        if self.x_min is None or self.x_max is None:
            raise ValueError("Bounds must be set before initializing asymptotes.")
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
        Update the moving asymptotes L and U.

        For k <= 1 (not enough history), simply initialize.
        For k >= 2, detect oscillation: if (x_k - x_{k-1}) and (x_{k-1} - x_{k-2})
        have opposite signs, the variable is oscillating, so we shrink the asymptote
        distance. Otherwise we enlarge it.
        """
        if self.L is None or self.U is None:
            self._initialize_asymptotes(x_k)
            return

        if k <= 1 or x_km1 is None or x_km2 is None:
            self._initialize_asymptotes(x_k)
            return

        diff1 = x_k - x_km1
        diff2 = x_km1 - x_km2
        opposite_sign = diff1 * diff2 < 0.0

        shrink = self.s
        enlarge = 1/np.sqrt(self.s) if self.s > 0 else 1.0

        self.L[opposite_sign] = x_k[opposite_sign] - shrink * (
            x_km1[opposite_sign] - self.L[opposite_sign]
        )
        self.U[opposite_sign] = x_k[opposite_sign] + shrink * (
            self.U[opposite_sign] - x_km1[opposite_sign]
        )
        self.L[~opposite_sign] = x_k[~opposite_sign] - (
            x_km1[~opposite_sign] - self.L[~opposite_sign]
        ) * enlarge
        self.U[~opposite_sign] = x_k[~opposite_sign] + (
            self.U[~opposite_sign] - x_km1[~opposite_sign]
        ) * enlarge
        
        eps = 1e-6 * (self.x_max - self.x_min)
        self.L = np.minimum(self.L, x_k - eps)
        self.U = np.maximum(self.U, x_k + eps)
        
    def _compute_move_limits(self, x: np.ndarray):
        if self.L is None or self.U is None:
            raise ValueError("Asymptotes must be initialized before computing move limits.")
        alpha_ = self.L + 0.1 * (x - self.L)
        beta_ = self.U - 0.1 * (self.U - x)
        
        alpha_ = np.minimum(alpha_, x - 1e-9)
        beta_ = np.maximum(beta_, x + 1e-9)
        
        alpha_ = np.maximum(alpha_, self.L + 1e-12) 
        beta_ = np.minimum(beta_, self.U - 1e-12)
        
        self.alpha_ = np.maximum(alpha_, self.x_min)
        self.beta_ = np.minimum(beta_, self.x_max)
        return self.alpha_, self.beta_ 
    
    def _set_bounds(self, x0: np.ndarray, x_min: np.ndarray | None, x_max: np.ndarray | None):
        if x_min is not None and x_max is not None:
            assert len(x0) == len(x_min) == len(x_max), "x0, x_min, and x_max must have the same length"
            self.x_min = np.asarray(x_min, dtype=float)
            self.x_max = np.asarray(x_max, dtype=float)
            self.n = len(self.x_min)
        elif self.x_min is None or self.x_max is None:
            raise ValueError("x_min and x_max must be provided either at initialization or when calling solve().")
    
    def _compute_pqr(self, k: int, x_k: np.ndarray):
        """
        compute p_k, q_k, r_k for the k-th function (objective or constraint) at the current point x_k.
        """        
        if k == 0: 
            x_k = np.asarray(x_k, dtype=float)
            f_val = self.objective_function(x_k)
            grad = self.objective_function_derivative(x_k)
        else:
            x_k = np.asarray(x_k, dtype=float)
            f_val = self.constraints[k-1](x_k)
            # use the gradient of f_{i} at x_k 
            grad = finite_difference(self.constraints[k-1], x_k)  
        
        denom_u = np.maximum(self.U - x_k, 1e-12)
        denom_l = np.maximum(x_k - self.L, 1e-12)
        p = np.maximum(denom_u ** 2 * grad, 0.0)
        q = np.maximum(-(denom_l ** 2) * grad, 0.0)
        r = f_val - np.sum(p / denom_u + q / denom_l)
        return p, q, r
    
    def _compute_next_xk(
            self,
            x_k: np.ndarray, y: np.ndarray,
            alpha_k: np.ndarray, beta_k: np.ndarray,
            p0: np.ndarray, q0: np.ndarray, 
            p: np.ndarray, q: np.ndarray
        ) -> np.ndarray:
        r""""
        l'_{j}(x_{j}, y) = \frac{p^{*}}{(U_{j} - x_{j})^{2}} - \frac{q^{*}}{(x_{j} - L_{j})^{2}}
        
        for l'(alpha_{j}, y) >= 0, we have x_{j} = alpha_{j}
        for l'(beta_{j}, y) <= 0, we have x_{j} = beta_{j}
        for l'(alpha_{j}, y) < 0 and l'(beta_{j}, y) > 0, we have x_{j} = \
            x_{j} = \frac{L_{j} \sqrt{p^{*}} + U_{j} \sqrt{q^{*}} }{\sqrt{p^{*} }+ \sqrt{q^{*}}} 
        
        where : 
            p^{*} = p_{0j} + \sum_{i=1}^{m} y_{i} p_{ij} 
            q^{*} = q_{0j} + \sum_{i=1}^{m} y_{i} q_{ij} 
        
        Compute the primal variable x given the dual variable y.
        """
        p_ast = p0 + (y @ p if y.size else 0.0)
        q_ast = q0 + (y @ q if y.size else 0.0)
        p_ast = np.maximum(p_ast, 0.0)
        q_ast = np.maximum(q_ast, 0.0)
        
        denom_alpha_u = np.maximum((self.U - alpha_k) ** 2, 1e-24)
        denom_alpha_l = np.maximum((alpha_k - self.L) ** 2, 1e-24)
        l_alpha = p_ast / denom_alpha_u - q_ast / denom_alpha_l   # l'_{j}(alpha_{j}, y)
        
        denom_beta_u = np.maximum((self.U - beta_k) ** 2, 1e-24)
        denom_beta_l = np.maximum((beta_k - self.L) ** 2, 1e-24)
        l_beta = p_ast / denom_beta_u - q_ast / denom_beta_l  # l'_{j}(beta_{j}, y) 
        
        x = np.empty_like(x_k)
        choose_alpha = l_alpha >= 0.0
        choose_beta = l_beta <= 0.0
        mid = ~(choose_alpha | choose_beta)
        
        x[choose_alpha] = alpha_k[choose_alpha]
        x[choose_beta] = beta_k[choose_beta]
        if np.any(mid):
            p_sq = np.sqrt(p_ast[mid])
            q_sq = np.sqrt(q_ast[mid])
            x[mid] = (self.L[mid] * p_sq + self.U[mid] * q_sq) / np.maximum(
                p_sq + q_sq, 1e-16
            )
        
        x = np.minimum(np.maximum(x, alpha_k), beta_k)
        return x 
    
    def _solve_subproblem(
        self,
        x_0: np.ndarray,
        alpha_k: np.ndarray,
        beta_k: np.ndarray,
        dual_max_iter: int = 50,
        dual_step: float = 1,
        dual_tol: float = 1e-5,
    ):
        # compute true bounds for the subproblem by intersecting with the move limits.
        x_k = np.asarray(x_0, dtype=float)
        p0, q0, r0 = self._compute_pqr(0, x_k)
        
        p = np.zeros((self.m, self.n))
        q = np.zeros((self.m, self.n))
        b = np.zeros(self.m)
        # pre-compute p, q, r for all constraints to speed up the dual optimization. 
        # hint : for m = 0, we have p, q, r = 0 
        for i in range(self.m):
            p[i], q[i], r_i = self._compute_pqr(i+1, x_k)  # here 
            target = 0.0 if self.cons_targets[i] is None else self.cons_targets[i]
            b[i] = target - r_i
        
        # initialize dual variable as 0 and optimize using projected gradient descent.
        y = np.zeros((self.m), dtype=float)
        x_current = self._compute_next_xk(x_k, y, alpha_k, beta_k, p0, q0, p, q)
        if self.m == 0:
            return x_current
        
        iter = 0
        for iter in range(dual_max_iter):
            denom_u = np.maximum(self.U - x_current, 1e-12)
            denom_l = np.maximum(x_current - self.L, 1e-12)
            
            grad = -b + (p / denom_u + q / denom_l).sum(axis=1)
            # for grad < 0, the constraint is satisfied, so we do not need to increase the dual variable.
            
            
            if np.linalg.norm(grad) < dual_tol:
                break
            y = np.maximum(0.0, y + grad * dual_step)
            # only compute from linearization point, so here should be x_k
            x_current = self._compute_next_xk(x_k, y, alpha_k, beta_k, p0, q0, p, q)
            
        if iter == dual_max_iter - 1:
            print("Warning: Dual optimization did not converge within the maximum number of iterations.")
        return x_current

    def solve(
        self,
        x0: np.ndarray,
        x_min: np.ndarray | None = None,
        x_max: np.ndarray | None = None,
        max_iter: int = 100,
        tol: float = 1e-6,
        dual_max_iter: int = 50,
        dual_step: float = 0.5,
        dual_tol: float = 1e-5,
    ) -> np.ndarray:
        
        x_k = np.asarray(x0, dtype=float)
        self._set_bounds(x_k, x_min, x_max)

        x_km1 = None
        x_km2 = None

        for k in range(max_iter):
            self._update_asymptotes(k, x_k, x_km1, x_km2)
            alpha_k, beta_k = self._compute_move_limits(x_k)
            x_new = self._solve_subproblem(
                x_k,
                alpha_k,
                beta_k,
                dual_max_iter=dual_max_iter,
                dual_step=dual_step,
                dual_tol=dual_tol,
            )
            print(f"Iteration {k+1}: Objective = {self.objective_function(x_new)}, U: {self.U}, L: {self.L}, x: {x_new}")
            if np.linalg.norm(x_new - x_k) < tol:
                x_k = x_new
                break

            x_km2 = x_km1
            x_km1 = x_k
            x_k = x_new

        return x_k
