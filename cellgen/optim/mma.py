import warnings

import numpy as np
from typing import Callable, Literal
from dataclasses import dataclass, field

from cellgen.utils import finite_difference

type MMA_Plugin = Literal[
    "Built_in", "GCMMA_MMA",
]

@dataclass
class MMAConfig:
    asyinit: float  = field(
        default=0.5,
        metadata={"help": "Initial asymptote scaling factor (s0 in essay)."},
    )  
    asydecr: float = field(
        default=0.7,
        metadata={"help": "Asymptote update scaling factor. (s in essay)"},
    )
    dual_max_iter: int = field(
        default=100,
        metadata={"help": "Maximum iterations for dual optimization."},
    )
    dual_step: float = field(
        default=1.0,
        metadata={"help": "Step size for dual variable updates."},
    )
    dual_tol: float = field(
        default=1e-3,
        metadata={"help": "Tolerance for dual optimization convergence."},
    )
    move: float = field(
        default=0.1,
        metadata={"help": "Move limit factor for per-iteration bound updates."},
    )
    auxiliary_penalty: float = field(
        default=1e6,
        metadata={"help": "Penalty factor for auxiliary variables in the subproblem."},
    )
    auxiliary_penalty_sq: float = field(
        default=1.0,
        metadata={"help": "Quadratic penalty factor for auxiliary variables in the subproblem."},
    )
    plugin_type: MMA_Plugin = field(
        default="Built_in",
        metadata={"help": "Which MMA plugin to use for solving the subproblem."},
        # GCMMA_MMA : Use MMA (Method of Moving Asymptotes) implemented by GCMMA-python (mmapy)
        # for original source code of GCMMA, see https://github.com/arjendeetman/GCMMA-MMA-Python
    )


class MMASolver:
    r"""
    An MMA solver in python for general gradient optimization problem

    .. math ::
        \begin{aligned}
        \text{minimize}  &  \quad f_{0} (x)  \\
        \text{subject to} &  \quad f_{i} (x) \leq  \hat{f}_{i} \qquad \text{for } i = 1, \dots m \\
        &  \quad  \underline{x}_{j} \leq  x_{j} \leq \overline{x}_{j}  \quad  \text{for } j = 1, \dots n \\
        \end{aligned}

    The function x and constraints are needed. For every `step`, the objective and
        its gradient is needed, use `add_constraint` to add a constraint function

    Args:
        low_bnd (np.ndarray | None): Lower bounds for design variables.
        up_bnd (np.ndarray | None): Upper bounds for design variables.

    .. seealso::
        The official MMA theory in original paper: https://doi.org/10.1002/nme.1620240207.

    This solver automatically record the history of design variables to update the asymptotes,
        use different solver for different problem, or call `clear_history` to reset the history.
    """
    def __init__(
        self,
        low_bnd: np.ndarray,
        up_bnd: np.ndarray,
        config: MMAConfig|None = None,
    ):
        self.m = 0
        self.config = config if config is not None else MMAConfig()
        self.constraints: list[Callable] = []
        self.constraint_derivatives: list[Callable] = []
        self.cons_targets: list[float | None] = []
        self.low_bnd = np.asarray(low_bnd, dtype=float).copy()
        self.up_bnd = np.asarray(up_bnd, dtype=float).copy()
        self.x_min = self.low_bnd.copy()  # prevent getting the inference
        self.x_max = self.up_bnd.copy()
        self.n = len(self.x_min)
        self.L: np.ndarray | None = None
        self.U: np.ndarray | None = None
        self.x_km1 = None
        self.x_km2 = None

    def clear_history(self):
        self.x_km1 = None
        self.x_km2 = None

    def add_constraint(
        self,
        f: Callable,
        df_dx: Callable| None = None,
    ):
        r"""
        Add a constraint function (define target in function) :

        .. math::
            f_i(x) \leq 0.

        This should be a linear function that can easily compute the gradient by finite difference.
        """
        self.constraints.append(f)
        if df_dx is None:
            warnings.warn("The derivative of the constraint is not provided, this will make solver less efficient.")
        self.constraint_derivatives.append(df_dx)
        self.cons_targets.append(0.0)
        self.m = self.m + 1

    def _set_bounds(self, x0: np.ndarray, x_min: np.ndarray | None, x_max: np.ndarray | None):
        """
        Update bounds x_min and x_max

        :param x0:
        :param x_min:
        :param x_max:
        :return:
        """
        if x_min is not None:
            assert len(x0) == len(x_min), "x0, x_min must have the same length"
            self.x_min = np.asarray(np.maximum(x_min, self.low_bnd), dtype=float)
        else:
            self.x_min = self.low_bnd.copy()
        if x_max is not None:
            assert len(x0) == len(x_max), "x0, x_max must have the same length"
            self.x_max = np.asarray(np.minimum(x_max, self.up_bnd), dtype=float)
        else:
            self.x_max = self.up_bnd.copy()

    def _initialize_asymptotes(self, x: np.ndarray):
        span = self.up_bnd - self.low_bnd
        self.L = np.maximum(x - span * self.config.asyinit, self.low_bnd)
        self.U = np.minimum(x + span * self.config.asyinit, self.up_bnd)

    def _update_asymptotes(
        self,
        x_k: np.ndarray,
        x_km1: np.ndarray | None,
        x_km2: np.ndarray | None = None,
    ):
        r"""
        Update the moving asymptotes L and U.

        For k <= 1 (not enough history), simply initialize.
        For k >= 2, detect oscillation: if (x_k - x_{k-1}) and (x_{k-1} - x_{k-2})

        When the points oscillate, shrink the asymptote :

        .. math::
            L_{j}^{(k)} = x_{j}^{(k)} - s(x_{j}^{(k-1)} - L_{j}^{(k-1)})  \\
            U_{j}^{(k)} = x_{j}^{(k)} + s (U_{j}^{(k-1)} - x_{j}^{(k-1)})

        And enlarge the asymptote when not oscillating:

        .. math::
            L_{j}^{(k)} =x_{j}^{(k)} - \frac{x_{j}^{(k-1)} - L_{j}^{(k-1)}}{s} \\
            U_{j}^{(k)}= x_{j}^{(k)} + \frac{U_{j}^{(k-1)} - x_{j}^{(k-1)}}{s}

        When 2 historical values have opposite signs, the variable is oscillating, so we shrink the asymptote
            distance. Otherwise, we enlarge it for a faster convergence.
        """
        if self.L is None or self.U is None:
            self._initialize_asymptotes(x_k)
            return

        if x_km1 is None or x_km2 is None:
            self._initialize_asymptotes(x_k)
            return

        diff1 = x_k - x_km1
        diff2 = x_km1 - x_km2
        osc = diff1 * diff2 < 0.0

        # `osc` is a boolean array, e.g., [True, False, True]
        gamma = np.where(osc, self.config.asydecr, 1.0 / np.sqrt(self.config.asydecr))
        eps = 1e-6 * (self.x_max - self.x_min)
        self.L = np.minimum(x_k - gamma * (x_km1 - self.L), x_k - eps)
        self.U = np.maximum(x_k + gamma * (self.U - x_km1), x_k + eps)

    def _compute_move_limits(self, x: np.ndarray):
        r"""
        Compute next asymptotes (move limits) alpha and beta based on current x and the asymptotes L and U.

        .. math::
            \alpha_{j}^{k}  = L_{j}^{(k)}+ 0.1 x_{j}^{(k)} \qquad  \beta_{j}^{k} = 0.9 U_{j}^{(k)} + 0.1 x_{j}^{(k)}
        
        so that : 
        
        .. math::
            L_{j}^{(k) } < \alpha_{j}^{(k)} < x_{j}^{(k)} < \beta_{j}^{(k)} < U_{j}^k

        :param x: the current design variable, used to compute the move limits alpha and beta based on the asymptotes L and U.
        :return:
        """
        if self.L is None or self.U is None:
            raise ValueError("Asymptotes must be initialized before computing move limits.")

        span = self.up_bnd - self.low_bnd
        alpha_ = np.maximum(self.L + 0.1 * (x - self.L), x - self.config.move * span)
        beta_ = np.minimum(self.U - 0.1 * (self.U - x), x + self.config.move * span)
        alpha_ = np.clip(alpha_, self.x_min, x - 1e-9)
        beta_ = np.clip(beta_, x + 1e-9, self.x_max)

        return alpha_, beta_

    def _precompute_pqr(self,
                        x_0: np.ndarray,
                        f0: float,
                        df_dx: np.ndarray) :
        r"""
        pre-compute p0, q0, r0 and p, q for all constraints to speed up the dual optimization.

        For subfunction :
        compute p_k, q_k, r_k for the k-th function (objective or constraint) at the current point x_k.
        .. math::
            p_{ij}^{(k)} = \begin{cases}
            (U_{j}^{(k)} - x_{j}^{(k)})^{2} \frac{ \partial f_{i} }{ \partial x_{j} }  &   \frac{ \partial f_{i}}{ \partial x_{j} } \geq  0  \\
            0  &  \text{others}
            \end{cases}

        .. math::
            q_{ij}^{(k)} = \begin{cases}
            - (x_{j}^{(k)} - L_{j}^{(k)})^{2} \frac{ \partial f_{i}}{ \partial x_{j} }  \qquad  \frac{ \partial f_{i} }{ \partial x_{j} }  < 0 \\
            0 \qquad \text{others}
            \end{cases}

        .. math::
            r_{i}^{(k)} = f_{i} (x^{(k)}) -  \sum_{j =1}^{n} \left( \frac{p_{ij}^{(k)}}{U_{j}^{(k)} - x_{j}^{(k)}} +  \frac{q_{ij}^{(k)}}{x_{j}^{(k)} - L_{j}^{(k)}}\right)

        :return: p0, q0, r0, p, q, b for the subproblem, where p0, q0, (r0) are for objective function, and p, q, b are for constraints.
        """
        grad_constraint = np.zeros((self.m, self.n))
        for i in range(self.m):
            grad_constraint[i, :] = self.constraint_derivatives[i](x_0) if \
                self.constraint_derivatives[i] is not None else finite_difference(self.constraints[i], x_0)

        def _compute_pqr(k: int):
            if k == 0:
                f_val = f0
                grad = df_dx
            else:
                f_val = self.constraints[k - 1](x_0)
                grad = grad_constraint[k - 1]

            denom_u = np.maximum(self.U - x_0, 1e-12)
            denom_l = np.maximum(x_0 - self.L, 1e-12)
            p_k = np.maximum(denom_u ** 2 * grad, 0.0)
            q_k = np.maximum(-(denom_l ** 2) * grad, 0.0)
            r = f_val - np.sum(p_k / denom_u + q_k / denom_l)
            return p_k, q_k, r

        p0, q0, r0 = _compute_pqr(0)
        p = np.zeros((self.m, self.n))
        q = np.zeros((self.m, self.n))
        b = np.zeros(self.m)

        # hint : for m = 0, we have p, q, r = 0
        for i in range(self.m):
            p[i, :], q[i, :], r_i = _compute_pqr(i + 1)
            target = 0.0 if self.cons_targets[i] is None else self.cons_targets[i]
            b[i] = target - r_i

        return p0, q0, r0, p, q, b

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
        Given dual variables :math:`y \geq 0`, compute the optimal primal x analytically.

        The Lagrangian derivative w.r.t. :math:`x_j` :

        .. math::
            dL/dx_j = p^*_j / (U_j - x_j)^2 - q^*_j / (x_j - L_j)^2

        where:

        .. math::
            p^*_j = p_{0j} + \sum_i y_i * p_{ij} \\
            q^*_j = q_{0j} + \sum_i y_i * q_{ij}

        Three cases per variable j:

        1. :math:`dL/dx_j(alpha_j) \geq 0 \implies x_{j} = \alpha_j`
        2. :math:`dL/dx_j(beta_j) \leq 0 \implies x_{j} = \beta_j`
        3. Interior optimum:
            .. math::
                x_{j} = \frac{L_{j} \sqrt{p^{*}} + U_{j} \sqrt{q^{*}} }{\sqrt{p^{*} }+ \sqrt{q^{*}}}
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
        alpha: np.ndarray,
        beta: np.ndarray,
        p0, q0, p, q, b,
    ):
        r"""Solve the subproblem of the MMA using Dual method for satisfying the constraints.

        Original Subproblem
        -------------------
        After adding the slack variable `s` and the Auxiliary variables `y` and `z`, the lagrangian can be written as :

        .. math::
            \begin{aligned}
            & \text{minimize}  &&  \psi (\boldsymbol{x}) =  \sum_{j = 1}^{n} \left(\frac{p_{0j}}{U_{j} - x_{j}} + \frac{q_{0j}}{x_{j} - L_{j}}\right) + a_{0} z + \sum_{i = 1}^{m} (c_{i} y_{i} +\frac{1}{2} d_{i} y_{i}^{2})  \\
            & \text{subject to}  &&   \sum_{j = 1}^{n} \left( \frac{p_{ij}}{ U_{j} - x_{j} } + \frac{q_{ij}}{x_{j} - L_{j}} \right) - a_{i} z_{i} - y_{i} \leq  b_{i} + s \qquad  \text{for } i = 1\dots  m   \\
            &  && \alpha_{j} \leq  x_{j} \leq  \beta_{j} \qquad   y_{i} \geq  0  \qquad z \geq  0 \qquad  s \geq  0
            \end{aligned}

        The Lagrangian of this problem is defined as :

        .. math::
            \begin{aligned}
            \mathcal{L}(x, y, z, \lambda, \xi, \eta, \mu, \zeta) &= \underbrace{\sum_{j=1}^n \left( \frac{p_{0j}}{U_j - x_j} +
            \frac{q_{0j}}{x_j - L_j} \right) + a_0 z + \sum_{i=1}^m \left( c_i y_i + \frac{1}{2} d_i y_i^2 \right)}_{\text{Objective } \psi} \\
            &+ \sum_{i=1}^m \lambda_i \left[ \sum_{j=1}^n \left( \frac{p_{ij}}{U_j - x_j} + \frac{q_{ij}}{x_j - L_j} \right) - a_i z - y_i - b_i +s\right] \\
            &+ \sum_{j=1}^n \xi_j (\alpha_j - x_j) + \sum_{j=1}^n \eta_j (x_j - \beta_j) \\
            &- \sum_{i=1}^m \mu_i y_i - \underbrace{ \zeta z }_{ L_{\zeta} }-s
            \end{aligned}

        We use PDIP (Primal-Dual Interior Point) method to solve this problem,
            and the dual variable is :math:`\lambda` for the first constraint,
            and :math:`\xi, \eta, \mu, \zeta` for the bound constraints and non-negativity constraints.

        :param alpha:
        :param beta:
        :return:
        """
        cfg = self.config
        # pre-compute p, q, r for all constraints to speed up the dual optimization.
        if cfg.plugin_type == "GCMMA_MMA":
            from mmapy import subsolv
            result = subsolv(
                m=self.m, n=self.n, epsimin=cfg.dual_tol, low=self.L.reshape(-1, 1), upp=self.U.reshape(-1, 1),
                alfa=alpha.reshape(-1, 1), beta=beta.reshape(-1, 1), p0=p0.reshape(-1, 1), q0=q0.reshape(-1, 1),
                P=p, Q=q, a0=1.0, a=np.zeros((self.m, 1)), b=b.reshape(-1, 1),
                c=np.full((self.m, 1), cfg.auxiliary_penalty),
                d=np.ones((self.m, cfg.auxiliary_penalty_sq)),
            )
            x_new = result[0].ravel()  # flatten back to 1-D vector
            return x_new
        elif cfg.plugin_type != "Built_in":
            raise ValueError(f"Unsupported MMA plugin type: {cfg.plugin_type}")

        # initialize dual variable as 0 and optimize using projected gradient descent.
        Lmbda = np.zeros(self.m, dtype=float)
        x_current = self._compute_next_xk(Lmbda, alpha, beta, p0, q0, p, q)
        if self.m == 0:
            # just take 1 step instead
            return x_current

        # ================ solve dual problem ==========================
        for iteration in range(cfg.dual_max_iter):
            denom_u = np.maximum(self.U - x_current, 1e-12)
            denom_l = np.maximum(x_current - self.L, 1e-12)

            # 2. Compute Objective Value  and derivative w.r.t. y
            grad = - b + (p / denom_u + q / denom_l).sum(axis=1)
            grad_norm = np.linalg.norm(grad)
            if grad_norm < cfg.dual_tol:
                break

            step = cfg.dual_step # adaptive step size to ensure stable convergence
            Lmbda = np.maximum(Lmbda + step * grad, 0.0)  # projected gradient descent to ensure y >= 0
            x_current = self._compute_next_xk(Lmbda, alpha, beta, p0, q0, p, q)

            if iteration == cfg.dual_max_iter - 1:
                warnings.warn(f"Dual optimization failed to converge, gradient norm is {np.linalg.norm(grad):.4e}.")
        return x_current

    def step(
        self,
        x0: np.ndarray,
        f0: float,
        df0_dx: np.ndarray,
        x_min: np.ndarray | None = None,
        x_max: np.ndarray | None = None,
    ) -> np.ndarray:
        """

        :param x0:
        :param f0: objective function at x0, i.e., f0 = f(x0)
        :param df0_dx: derivative of objective function, if None, it will be computed by finite difference,
                which is less efficient.
        :param x_min:
        :param x_max:
        :return:
            updated design variable x_new after one step of MMA optimization.
        """
        cfg = self.config
        x_k = np.asarray(x0, dtype=float)
        self._set_bounds(x_k, x_min, x_max)
        self._update_asymptotes(x_k, self.x_km1, self.x_km2)
        alpha_k, beta_k = self._compute_move_limits(x_k)

        p0, q0, r0, p, q, b = self._precompute_pqr(x_k, f0, df0_dx)
        x_new = self._solve_subproblem(
            alpha_k, beta_k, p0, q0, p, q, b
        )
        self.x_km2 = self.x_km1
        self.x_km1 = x_k
        return x_new
