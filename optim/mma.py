import numpy as np
from abc import ABC, abstractmethod
from typing import Callable
from dataclasses import dataclass, field
import matplotlib.pyplot as plt

from cellgen.utils import finite_difference
from tqdm import tqdm

@dataclass
class MMAConfig:
    s0: float  = field(
        default=0.5,
        metadata={"help": "Initial asymptote scaling factor."},    
    )  
    s: float = field(
        default=0.7,
        metadata={"help": "Asymptote update scaling factor."},
    )
    show_convergence_plot: bool = field(
        default=False,
        metadata={"help": "Whether to show convergence plot after optimization."},
    )
    max_plot_variables: int = field(
        default=3,
        metadata={"help": "Maximum number of variables to plot in convergence plot."},
    )
    plot_dpi: int = field(
        default=150,
        metadata={"help": "DPI for convergence plots."},
    )
    plot_style: str = field(
        default="seaborn-v0_8-paper",
        metadata={"help": "Matplotlib style for plots."},
    )

class MMAProblem(ABC):
    r"""
    A MMA problem solver in python for general gradient optimization problem

    .. math ::
        \begin{aligned}
        \text{minimize}  &  \quad f_{0} (x)  \\
        \text{subject to} &  \quad f_{i} (x) \leq  \hat{f}_{i} \qquad \text{for } i = 1, \dots m \\
        &  \quad  \underline{x}_{j} \leq  x_{j} \leq \overline{x}_{j}  \quad  \text{for } j = 1, \dots n \\
        \end{aligned}

    The function x and constraints are needed. by default it use finite difference to compute gradient,

    but users can also override the objective_function_derivative method to provide more efficient gradient computation.
    """
    def __init__(
        self,
        x_min: np.ndarray | None = None,
        x_max: np.ndarray | None = None,
        design_mask: np.ndarray | None = None,
        config: MMAConfig = MMAConfig(),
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
        self.x_min = None if x_min is None else np.asarray(x_min, dtype=float)
        self.x_max = None if x_max is None else np.asarray(x_max, dtype=float)
        self.n = len(self.x_min) if self.x_min is not None else None
        self.L: np.ndarray | None = None
        self.U: np.ndarray | None = None
        self.config = config
    
    @abstractmethod
    def objective_function(self, x: np.ndarray):
        raise NotImplementedError("Should be implemented by subclass")
    
    def objective_function_derivative(self, x: np.ndarray):
        """
        By default it uses finite difference to compute the gradient. 
        Can be overridden by subclass for efficiency.
        """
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
        self.L = x - span * self.config.s0
        self.U = x + span * self.config.s0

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
        osc = diff1 * diff2 < 0.0

        shrink = self.config.s if np.any(osc) else 1.0
        enlarge = 1/np.sqrt(self.config.s) if self.config.s > 0 else 1.0

        self.L[osc] = x_k[osc] - shrink * (
            x_km1[osc] - self.L[osc]
        )
        self.U[osc] = x_k[osc] + shrink * (
            self.U[osc] - x_km1[osc]
        )
        self.L[~osc] = x_k[~osc] - (
            x_km1[~osc] - self.L[~osc]
        ) * enlarge
        self.U[~osc] = x_k[~osc] + (
            self.U[~osc] - x_km1[~osc]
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
        
        alpha_ = np.maximum(alpha_, self.L + 1e-12, self.x_min)
        beta_ = np.minimum(beta_, self.U - 1e-12, self.x_max)
        return alpha_, beta_ 
    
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
        y: np.ndarray,
        alpha_k: np.ndarray,
        beta_k: np.ndarray,
        p0: np.ndarray,
        q0: np.ndarray,
        p: np.ndarray,
        q: np.ndarray,
    ) -> np.ndarray:
        r"""
        Given dual variables y >= 0, compute the optimal primal x analytically.

        The Lagrangian derivative w.r.t. x_j:
            dL/dx_j = p*_j / (U_j - x_j)^2 - q*_j / (x_j - L_j)^2

        where:
            p*_j = p_{0j} + sum_i y_i * p_{ij}
            q*_j = q_{0j} + sum_i y_i * q_{ij}

        Three cases per variable j:
        1) dL/dx_j(alpha_j) >= 0 => x_j = alpha_j
        2) dL/dx_j(beta_j)  <= 0 => x_j = beta_j
        3) Interior optimum:
            x_j = (L_j * sqrt(p*_j) + U_j * sqrt(q*_j)) / (sqrt(p*_j) + sqrt(q*_j))
        """
        p_ast = p0 + (y @ p if y.size else 0.0)
        q_ast = q0 + (y @ q if y.size else 0.0)
        p_ast = np.maximum(p_ast, 0.0)
        q_ast = np.maximum(q_ast, 0.0)

        denom_alpha_u = np.maximum((self.U - alpha_k) ** 2, 1e-24)
        denom_alpha_l = np.maximum((alpha_k - self.L) ** 2, 1e-24)
        l_alpha = p_ast / denom_alpha_u - q_ast / denom_alpha_l

        denom_beta_u = np.maximum((self.U - beta_k) ** 2, 1e-24)
        denom_beta_l = np.maximum((beta_k - self.L) ** 2, 1e-24)
        l_beta = p_ast / denom_beta_u - q_ast / denom_beta_l

        x = np.empty_like(alpha_k)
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

        x = np.clip(x, alpha_k, beta_k)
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
        x_current = self._compute_next_xk(y, alpha_k, beta_k, p0, q0, p, q)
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
            x_current = self._compute_next_xk(y, alpha_k, beta_k, p0, q0, p, q)
            
        if iter == dual_max_iter - 1:
            print("Warning: Dual optimization did not converge within the maximum number of iterations.")
        return x_current

    def _plot_convergence(
        self,
        L_history: list[np.ndarray],
        U_history: list[np.ndarray],
        alpha_history: list[np.ndarray],
        beta_history: list[np.ndarray],
        xk_history: list[np.ndarray],
        obj_history: list[float],
    ):
        """
        Create publication-quality convergence plots for MMA optimization.

        Shows:
        1. Asymptote evolution (L, U) and move limits (α, β) for each variable
        2. Design variable evolution
        3. Objective function convergence
        """
        cfg = self.config
        n_vars = min(self.n, cfg.max_plot_variables)
        
        # Use publication-quality style
        try:
            plt.style.use(cfg.plot_style)
        except:
            plt.style.use('seaborn-v0_8-paper')
        
        # Create figure with subplots
        fig = plt.figure(figsize=(14, 4 * n_vars + 2), dpi=cfg.plot_dpi)
        gs = fig.add_gridspec(n_vars + 1, 2, hspace=0.35, wspace=0.3)
        
        iterations = np.arange(len(L_history))
        
        # Color scheme
        colors = {
            'L': '#1f77b4',      # Blue
            'U': '#ff7f0e',      # Orange
            'alpha': '#2ca02c',  # Green
            'beta': '#d62728',   # Red
            'x': '#9467bd',      # Purple
            'obj': '#8c564b',    # Brown
        }
        
        # Plot asymptotes and move limits for each variable
        for i in range(n_vars):
            ax = fig.add_subplot(gs[i, 0])
            
            L_vals = [L[i] for L in L_history]
            U_vals = [U[i] for U in U_history]
            alpha_vals = [alpha[i] for alpha in alpha_history]
            beta_vals = [beta[i] for beta in beta_history]
            x_vals = [x[i] for x in xk_history]
            
            # Plot asymptotes with shaded region
            ax.fill_between(iterations, L_vals, U_vals, 
                    alpha=0.15, color='gray', label='Asymptote region')
            ax.plot(iterations, L_vals, '--', color=colors['L'], 
                linewidth=1.5, label=r'$L_{' + str(i+1) + '}$ (lower asymptote)')
            ax.plot(iterations, U_vals, '--', color=colors['U'], 
                linewidth=1.5, label=r'$U_{' + str(i+1) + '}$ (upper asymptote)')
            
            # Plot move limits
            ax.plot(iterations, alpha_vals, ':', color=colors['alpha'], 
                linewidth=1.5, label=r'$\alpha_{' + str(i+1) + '}$ (lower move limit)')
            ax.plot(iterations, beta_vals, ':', color=colors['beta'], 
                linewidth=1.5, label=r'$\beta_{' + str(i+1) + '}$ (upper move limit)')
            
            # Plot design variable
            ax.plot(iterations, x_vals, '-', color=colors['x'], 
                linewidth=2, label=r'$x_{' + str(i+1) + '}$ (design variable)', zorder=10)
            ax.scatter(iterations, x_vals, s=15, color=colors['x'], 
                    zorder=11, edgecolors='white', linewidths=0.5)
            
            # Plot bounds
            if self.x_min is not None and self.x_max is not None:
                ax.axhline(self.x_min[i], color='k', linestyle='-', 
                        linewidth=0.8, alpha=0.3, label='Design bounds')
                ax.axhline(self.x_max[i], color='k', linestyle='-', 
                        linewidth=0.8, alpha=0.3)
            
            ax.set_xlabel('Iteration', fontsize=11, fontweight='medium')
            ax.set_ylabel(f'Variable $x_{i+1}$', fontsize=11, fontweight='medium')
            ax.set_title(f'Asymptote Evolution for Variable $x_{i+1}$', 
                        fontsize=12, fontweight='bold', pad=10)
            ax.legend(loc='best', frameon=True, shadow=True, fontsize=9)
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
            ax.tick_params(labelsize=10)
            
        # Plot design variable trajectories
        ax_vars = fig.add_subplot(gs[:n_vars, 1])
        for i in range(n_vars):
            x_vals = [x[i] for x in xk_history]
            ax_vars.plot(iterations, x_vals, '-o', linewidth=2, markersize=4,
                        label=f'$x_{i+1}$', alpha=0.8)
        
        ax_vars.set_xlabel('Iteration', fontsize=11, fontweight='medium')
        ax_vars.set_ylabel('Design Variable Value', fontsize=11, fontweight='medium')
        ax_vars.set_title('Design Variable Convergence', 
            fontsize=12, fontweight='bold', pad=10)
        ax_vars.legend(loc='best', frameon=True, shadow=True, fontsize=10)
        ax_vars.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax_vars.tick_params(labelsize=10)
        
        # Plot objective function convergence
        ax_obj = fig.add_subplot(gs[n_vars, :])
        ax_obj.plot(iterations, obj_history, '-o', color=colors['obj'], 
            linewidth=2.5, markersize=5, markerfacecolor='white',
            markeredgewidth=1.5, label='Objective value')
        
        # Add horizontal line at final value
        final_obj = obj_history[-1]
        ax_obj.axhline(final_obj, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        ax_obj.text(len(iterations) * 0.98, final_obj, 
                f'  Final: {final_obj:.6f}',
            verticalalignment='bottom', horizontalalignment='right',
                fontsize=10, bbox=dict(boxstyle='round,pad=0.5', 
                facecolor='white', alpha=0.8))
        
        ax_obj.set_xlabel('Iteration', fontsize=11, fontweight='medium')
        ax_obj.set_ylabel('Objective Function $f_0(x)$', fontsize=11, fontweight='medium')
        ax_obj.set_title('Objective Function Convergence', 
                        fontsize=12, fontweight='bold', pad=10)
        ax_obj.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax_obj.tick_params(labelsize=10)
        ax_obj.legend(loc='best', frameon=True, shadow=True, fontsize=10)
        
        # Add overall title
        fig.suptitle('MMA Optimization Convergence Analysis', 
                    fontsize=14, fontweight='bold', y=0.995)
        
        plt.tight_layout()
        plt.show()
    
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
        cfg = self.config
        x_k = np.asarray(x0, dtype=float)
        self._set_bounds(x_k, x_min, x_max)

        x_km1 = None
        x_km2 = None
        
        if cfg.show_convergence_plot:
            L_history = []
            U_history = []
            alpha_history = []
            beta_history = []
            xk_history = []
            obj_history = []
            
        progressbar = tqdm(range(max_iter), desc="MMA Optimization", unit="iter")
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
            obj_new = self.objective_function(x_new)
            
            if cfg.show_convergence_plot:
                cut = cfg.max_plot_variables
                L_history.append(self.L.copy()[:cut])
                U_history.append(self.U.copy()[:cut])
                alpha_history.append(alpha_k.copy()[:cut])
                beta_history.append(beta_k.copy()[:cut])
                xk_history.append(x_k.copy()[:cut])
                obj_history.append(obj_new)
                
            if np.linalg.norm(x_new - x_k) < tol:
                x_k = x_new
                break
            progressbar.set_postfix({"Objective": obj_new })
            x_km2 = x_km1
            x_km1 = x_k
            x_k = x_new
            progressbar.update(1) 
            
        if cfg.show_convergence_plot:
            self._plot_convergence(
                L_history, U_history, alpha_history, beta_history,
                xk_history, obj_history
            )
            
        return x_k
