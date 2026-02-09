import numpy as np
from dolfinx import fem, mesh
import ufl
from abc import abstractmethod, ABC
from typing import Callable


class MMAProblem(ABC):
    def __init__(self, x_min: np.ndarray, x_max: np.ndarray):
        assert len(x_min) == len(x_max), "x_min and x_max must have the same length"
        self.m = 0   # number of constraints 
        self.n = len(x_min) 
        self.constraints = [] 
        self.constraint_derivatives = []
        self.cons_targets = []
        self.x_min = x_min 
        self.x_max = x_max 

    @abstractmethod
    def objective_function(self, x: np.ndarray):
        raise NotImplementedError("Should be implemented by subclass")
    
    def add_constraint(self, f: Callable, df_dx: Callable, target: float):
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

    def iter_asymptotic(self, x: np.ndarray):
        """
        Perform the asymptotic expansion / contraction for MMA. 
        
        To solve the mma problem, we still need the derivate of every f
            against every x at each step 
        """
        # initialize the asymptotic expansion / contraction bounds 
        L_k = self.x_min 
        U_k = self.x_max 
        alpha_ = self.x_min + 0.1 * (x - self.x_min)    # lower bound 
        beta_ = self.x_max - 0.1 * (self.x_max - self.x)    # upper bound  
        
        x_k = x.copy()
        for i in range(self.m):
            # compute p_ij for each constraint i and variable j
            f_xk = self.constraints[i](x_k) 
            dfdx = self.constraint_derivatives[i](x_k) 
            p_k = max((U - x_k) **2 * dfdx, 0)    # when df/dx > 0 
            q_k = max(-(x_k - L) **2 * dfdx, 0)   # when df/dx < 0 
            r_k = f_xk - np.sum(p_k / (U - x_k) + q_k / (x_k - L))
            
            # compute f_{i}^{(k)}(x) for each constraint i 
            fk_x = r_k + np.sum(p_k / (U - x) + q_k / (x - L))
            
    def solve(max_iter=100, tol=1e-6):
        print("MMA optimization started.")
        for iter in range(max_iter):
            
            if iter > 0 and np.random.rand() < tol:
                break
        print("MMA optimization finished.")