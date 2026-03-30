import numpy as np
from typing import Callable
from dataclasses import dataclass, field

from cellgen.utils import finite_difference


@dataclass
class MMAConfig:
    asyinit: float = field(
        default=0.5,
        metadata={"help": "Initial asymptote scaling factor (s0 in essay)."},
    )
    asydecr: float = field(
        default=0.7,
        metadata={"help": "Asymptote update scaling factor. (s in essay)"},
    )
    dual_max_iter: int = field(
        default=50,
        metadata={"help": "Maximum Newton iterations for dual optimization. "
                           "Newton converges quadratically so 50 is more than enough."},
    )
    dual_tol: float = field(
        default=1e-8,
        metadata={"help": "Absolute tolerance on the dual gradient norm for convergence."},
    )
    dual_ls_alpha: float = field(
        default=0.1,
        metadata={"help": "Armijo sufficient-decrease parameter for dual backtracking (0 < c < 0.5)."},
    )
    dual_ls_rho: float = field(
        default=0.5,
        metadata={"help": "Step shrinkage factor for dual backtracking line search (0 < rho < 1)."},
    )
    dual_ls_max_iter: int = field(
        default=30,
        metadata={"help": "Maximum backtracking steps per Newton iteration."},
    )
    move: float = field(
        default=0.2,
        metadata={"help": "Move limit factor for per-iteration bound updates."},
    )


class MMASolver:
    r"""
    An MMA solver in Python for the general gradient optimization problem

    .. math::
        \begin{aligned}
        \text{minimize}  &  \quad f_{0}(x)  \\
        \text{subject to}&  \quad f_{i}(x) \leq \hat{f}_{i} \quad i=1,\dots,m \\
                         &  \quad \underline{x}_j \leq x_j \leq \overline{x}_j \quad j=1,\dots,n
        \end{aligned}

    The dual subproblem is solved by **projected Newton** rather than fixed-step gradient
    ascent.  The dual objective W(y) is concave (negative semi-definite Hessian) and
    smooth on the interior, so Newton converges quadratically and requires no problem-
    dependent step-size parameter.

    .. seealso::
        Svanberg (1987) https://doi.org/10.1002/nme.1620240207
    """

    def __init__(
        self,
        low_bnd: np.ndarray,
        up_bnd: np.ndarray,
        config: MMAConfig | None = None,
    ):
        self.m = 0
        self.config = config if config is not None else MMAConfig()
        self.constraints: list[Callable] = []
        self.constraint_derivatives: list[Callable] = []
        self.cons_targets: list[float | None] = []
        self.low_bnd = np.asarray(low_bnd, dtype=float).copy()
        self.up_bnd = np.asarray(up_bnd, dtype=float).copy()
        self.x_min = self.low_bnd.copy()
        self.x_max = self.up_bnd.copy()
        self.n = len(self.x_min)
        self.L: np.ndarray | None = None
        self.U: np.ndarray | None = None
        self.x_km1: np.ndarray | None = None
        self.x_km2: np.ndarray | None = None

    def clear_history(self):
        self.x_km1 = None
        self.x_km2 = None

    def add_constraint(
        self,
        f: Callable,
        df_dx: Callable | None = None,
    ):
        """Add a constraint f_i(x) <= target."""
        self.constraints.append(f)
        self.constraint_derivatives.append(df_dx)
        self.cons_targets.append(0.0)
        self.m += 1

    # ------------------------------------------------------------------
    # Asymptote management
    # ------------------------------------------------------------------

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
        Update moving asymptotes L, U.

        Per-element oscillation detection: if (x_k - x_{k-1}) and (x_{k-1} - x_{k-2})
        have opposite signs, shrink the asymptote distance by ``asydecr``; otherwise
        enlarge it by ``1/sqrt(asydecr)``.
        """
        if self.L is None or self.U is None or x_km1 is None or x_km2 is None:
            self._initialize_asymptotes(x_k)
            return

        osc = (x_k - x_km1) * (x_km1 - x_km2) < 0.0
        gamma = np.where(osc, self.config.asydecr, 1.0 / np.sqrt(self.config.asydecr))
        eps = 1e-6 * (self.x_max - self.x_min)
        self.L = np.minimum(x_k - gamma * (x_km1 - self.L), x_k - eps)
        self.U = np.maximum(x_k + gamma * (self.U - x_km1), x_k + eps)

    def _compute_move_limits(self, x: np.ndarray):
        if self.L is None or self.U is None:
            raise ValueError("Asymptotes must be initialised before computing move limits.")
        span = self.up_bnd - self.low_bnd
        alpha_ = np.maximum(self.L + 0.1 * (x - self.L), x - self.config.move * span)
        beta_  = np.minimum(self.U - 0.1 * (self.U - x), x + self.config.move * span)
        alpha_ = np.clip(alpha_, self.x_min, x - 1e-9)
        beta_  = np.clip(beta_,  x + 1e-9,  self.x_max)
        return alpha_, beta_

    def _set_bounds(self, x0, x_min, x_max):
        if x_min is not None:
            assert len(x0) == len(x_min)
            self.x_min = np.asarray(np.maximum(x_min, self.low_bnd), dtype=float)
        else:
            self.x_min = self.low_bnd.copy()
        if x_max is not None:
            assert len(x0) == len(x_max)
            self.x_max = np.asarray(np.minimum(x_max, self.up_bnd), dtype=float)
        else:
            self.x_max = self.up_bnd.copy()

    # ------------------------------------------------------------------
    # MMA approximation coefficients
    # ------------------------------------------------------------------

    def _compute_pqr(self, k, x_k, f=None, df_dx=None):
        r"""
        Compute the MMA convex approximation coefficients p, q, r for function k.

        .. math::
            p_{ij} = \max(0,\; (U_j - x_j)^2 \partial_j f_i)
            q_{ij} = \max(0, -(x_j - L_j)^2 \partial_j f_i)
            r_i    = f_i(x) - \sum_j [p_{ij}/(U_j-x_j) + q_{ij}/(x_j-L_j)]
        """
        if k == 0:
            assert f is not None and df_dx is not None
            f_val = f
            grad  = df_dx
        else:
            x_k   = np.asarray(x_k, dtype=float)
            f_val = self.constraints[k - 1](x_k)
            deriv = self.constraint_derivatives[k - 1]
            grad  = deriv(x_k) if deriv is not None else finite_difference(self.constraints[k - 1], x_k)

        denom_u = np.maximum(self.U - x_k, 1e-12)
        denom_l = np.maximum(x_k - self.L, 1e-12)
        p = np.maximum( denom_u ** 2 * grad, 0.0)
        q = np.maximum(-denom_l ** 2 * grad, 0.0)
        r = f_val - np.sum(p / denom_u + q / denom_l)
        return p, q, r

    # ------------------------------------------------------------------
    # Primal solve given dual y  (closed-form, O(n))
    # ------------------------------------------------------------------

    def _primal_from_dual(
        self,
        y: np.ndarray,
        alpha_k: np.ndarray,
        beta_k: np.ndarray,
        p0: np.ndarray,
        q0: np.ndarray,
        p: np.ndarray,   # (m, n)
        q: np.ndarray,   # (m, n)
    ) -> np.ndarray:
        r"""
        Solve for x*(y) analytically.

        Interior optimum (when neither bound is active):

        .. math::
            x_j^* = \frac{L_j \sqrt{p_j^*} + U_j \sqrt{q_j^*}}{\sqrt{p_j^*} + \sqrt{q_j^*}}

        Boundary cases apply when the KKT condition at alpha or beta is non-negative/
        non-positive respectively.
        """
        p_ast = p0 + (y @ p if y.size else 0.0)
        q_ast = q0 + (y @ q if y.size else 0.0)
        p_ast = np.maximum(p_ast, 0.0)
        q_ast = np.maximum(q_ast, 0.0)

        l_alpha = p_ast / np.maximum((self.U - alpha_k) ** 2, 1e-24) \
                - q_ast / np.maximum((alpha_k - self.L) ** 2, 1e-24)
        l_beta  = p_ast / np.maximum((self.U - beta_k)  ** 2, 1e-24) \
                - q_ast / np.maximum((beta_k  - self.L) ** 2, 1e-24)

        x = np.empty_like(alpha_k)
        at_alpha = l_alpha >= 0.0
        at_beta  = l_beta  <= 0.0
        mid      = ~(at_alpha | at_beta)

        x[at_alpha] = alpha_k[at_alpha]
        x[at_beta]  = beta_k[at_beta]

        if np.any(mid):
            ps = np.sqrt(p_ast[mid])
            qs = np.sqrt(q_ast[mid])
            x[mid] = (self.L[mid] * ps + self.U[mid] * qs) / np.maximum(ps + qs, 1e-16)

        return np.clip(x, alpha_k, beta_k)

    # ------------------------------------------------------------------
    # Dual gradient and Hessian  (exact, O(n), no matrix inversion)
    # ------------------------------------------------------------------

    def _dual_grad_hess(
        self,
        y: np.ndarray,
        x: np.ndarray,          # primal x*(y), already computed
        b: np.ndarray,          # (m,)  RHS vector
        p: np.ndarray,          # (m, n) constraint p-coefficients
        q: np.ndarray,          # (m, n) constraint q-coefficients
        p0: np.ndarray,         # (n,) objective p-coefficients
        q0: np.ndarray,         # (n,) objective q-coefficients
        alpha_k: np.ndarray,
        beta_k: np.ndarray,
    ):
        r"""
        Return (grad, H) where:

        .. math::
            g_i = -b_i + \sum_j \left[\frac{p_{ij}}{U_j - x_j} + \frac{q_{ij}}{x_j - L_j}\right]

        The Hessian of the dual W(y) is **negative semi-definite** (W is concave).
        For interior variables (those not clamped to alpha or beta):

        .. math::
            H_{ik} = -\sum_{j \in \mathrm{int}} \frac{(p_{ij} \, q_j^* + q_{ij} \, p_j^*)
                      (p_{kj} \, q_j^* + q_{kj} \, p_j^*)}
                     {2 \, (p_j^*)^{3/2} (q_j^*)^{1/2} \, (\sqrt{p_j^*}+\sqrt{q_j^*})^2}
                     \cdot \frac{U_j - L_j}{1}

        For boundary variables dx*/dy = 0, so they contribute nothing to H.

        We compute H as  H = -A^T A  where A[i,j] is the per-variable contribution,
        which is exact and cheap.
        """
        p_ast = np.maximum(p0 + (y @ p if y.size else 0.0), 0.0)
        q_ast = np.maximum(q0 + (y @ q if y.size else 0.0), 0.0)

        dU = np.maximum(self.U - x, 1e-12)
        dL = np.maximum(x - self.L, 1e-12)

        # gradient  (m,)
        grad = -b + (p / dU + q / dL).sum(axis=1)

        # Hessian: only interior points contribute
        at_alpha = x <= alpha_k + 1e-14
        at_beta  = x >= beta_k  - 1e-14
        interior = ~(at_alpha | at_beta)    # (n,) boolean mask

        H = np.zeros((self.m, self.m))
        if np.any(interior):
            ps = np.sqrt(p_ast[interior])   # (n_int,)
            qs = np.sqrt(q_ast[interior])   # (n_int,)
            denom = np.maximum(ps + qs, 1e-16)

            # dx*/dy_i for each interior variable:
            #   dx*/dy_i = (p_i*sqrt(q*) - q_i*sqrt(p*)) / (2*sqrt(p*)*(sqrt(p*)+sqrt(q*))^2 * ... )
            # Full derivation gives the following weight per interior variable:
            # w_j = (U_j - L_j)^2 / [ 4 * p_j^* * (sqrt(p_j*) + sqrt(q_j*))^2 ]
            # and  dg_i/dy_k = -sum_j w_j * A_ij * A_kj
            # where A_ij = p_ij/sqrt(p_j*) + q_ij/sqrt(q_j*)  (sensitivity of x_j* to y_i)
            UL = (self.U[interior] - self.L[interior])   # (n_int,)
            w  = UL ** 2 / np.maximum(4.0 * p_ast[interior] * denom ** 2, 1e-40)  # (n_int,)

            # A[i, j_int] = p[i,int]/ps - q[i,int]/qs  ... careful with sign
            # From x* = (L*sqrt(p*) + U*sqrt(q*))/(sqrt(p*)+sqrt(q*)):
            # dx*/dp* = (U-L)*sqrt(q*) / (2*sqrt(p*)*(sqrt(p*)+sqrt(q*))^2)  -- positive
            # dx*/dq* = (L-U)*sqrt(p*) / (2*sqrt(q*)*(sqrt(p*)+sqrt(q*))^2)  -- negative
            # dp*/dy_i = p[i,j];  dq*/dy_i = q[i,j]
            # dx*/dy_i = dx*/dp* * p[i,j] + dx*/dq* * q[i,j]
            #          = (U-L)/[2*(sp+sq)^2] * (p[i,j]/sp - q[i,j]/sq)
            # -> w_j * (p[i,j]/ps_j - q[i,j]/qs_j)  is the per-j contribution to dg_i/dy_k

            p_int = p[:, interior]   # (m, n_int)
            q_int = q[:, interior]   # (m, n_int)

            # sens[i, j_int] = dg_i/dx_j * dx_j/dy_i  (not symmetric in i vs k)
            # H[i,k] = -sum_j (dx_j/dy_i)(dx_j/dy_k) / (dx_j/dx_j)... simplify:
            # A[i, j] = (p_ij/ps_j - q_ij/qs_j)  (m, n_int)
            A = p_int / np.maximum(ps, 1e-16) - q_int / np.maximum(qs, 1e-16)   # (m, n_int)
            # H = -A @ diag(w) @ A^T
            Aw = A * w[np.newaxis, :]    # (m, n_int)
            H  = -(Aw @ A.T)             # (m, m)  negative semi-definite

        return grad, H

    # ------------------------------------------------------------------
    # Dual objective value  (for Armijo line search)
    # ------------------------------------------------------------------

    def _dual_value(
        self,
        y: np.ndarray,
        x: np.ndarray,
        b: np.ndarray,
        p0: np.ndarray,
        q0: np.ndarray,
        p: np.ndarray,
        q: np.ndarray,
        r0: float,
    ) -> float:
        r"""
        W(y) = r0 - y^T b + sum_j [ p*_j/(U_j - x_j) + q*_j/(x_j - L_j) ]

        (At the primal optimum x*(y) this equals the dual function value.)
        """
        p_ast = np.maximum(p0 + (y @ p if y.size else 0.0), 0.0)
        q_ast = np.maximum(q0 + (y @ q if y.size else 0.0), 0.0)
        dU = np.maximum(self.U - x, 1e-12)
        dL = np.maximum(x - self.L, 1e-12)
        return float(r0 - y @ b + np.sum(p_ast / dU + q_ast / dL))

    # ------------------------------------------------------------------
    # Main dual solver: projected Newton with backtracking line search
    # ------------------------------------------------------------------

    def _solve_subproblem(
        self,
        x_0: np.ndarray,
        f0: float,
        df_dx: np.ndarray,
        alpha_k: np.ndarray,
        beta_k: np.ndarray,
    ) -> np.ndarray:
        r"""
        Solve the MMA subproblem via **projected Newton** on the dual.

        The dual W(y) is concave, so Newton's direction is always an ascent direction.
        A backtracking Armijo line search ensures sufficient increase and handles the
        non-smooth projection onto y >= 0.

        **Why this replaces fixed-step gradient ascent:**

        The optimal step for gradient ascent is alpha* = 1/lambda_max(H).  lambda_max
        scales with problem data -- in particular with the ratio of constraint-to-objective
        sensitivity magnitude and with the element volume.  Any fixed ``dual_step`` is
        either too large (divergence) or too small (thousands of iterations required).
        Newton divides the gradient by the local curvature at each step, making the
        update scale-invariant:  convergence in O(10) iterations regardless of mesh
        size or sensitivity magnitude.

        **Algorithm:**
        1. Compute p, q, r for objective and all constraints (once, O(n)).
        2. Initialize y = 0.
        3. Compute x*(y) analytically  (O(n)).
        4. Compute grad g and Hessian H analytically from x*(y)  (O(n*m^2)).
        5. Solve H * dy = -g  (m x m system, tiny).
        6. Project onto y >= 0 with backtracking Armijo line search on W(y).
        7. Repeat from 3 until ||g|| < tol.
        """
        cfg = self.config
        x_k = np.asarray(x_0, dtype=float)

        # --- pre-compute MMA coefficients (fixed for this outer iteration) ---
        p0, q0, r0 = self._compute_pqr(0, x_k, f0, df_dx)

        p = np.zeros((self.m, self.n))
        q = np.zeros((self.m, self.n))
        b = np.zeros(self.m)

        for i in range(self.m):
            p[i, :], q[i, :], r_i = self._compute_pqr(i + 1, x_k)
            target  = 0.0 if self.cons_targets[i] is None else self.cons_targets[i]
            b[i]    = target - r_i

        # --- unconstrained case ---
        y = np.zeros(self.m, dtype=float)
        x_current = self._primal_from_dual(y, alpha_k, beta_k, p0, q0, p, q)
        if self.m == 0:
            return x_current

        # --- projected Newton loop ---
        for it in range(cfg.dual_max_iter):
            grad, H = self._dual_grad_hess(
                y, x_current, b, p, q, p0, q0, alpha_k, beta_k
            )

            g_norm = np.linalg.norm(grad)
            if g_norm < cfg.dual_tol:
                break

            # Newton direction: solve H dy = -grad
            # H is (m x m), negative semi-definite. We want to *maximise* W,
            # so the Newton step for maximisation is dy = -H^{-1} g.
            # For m == 1 this is just a scalar division.
            try:
                # Regularise slightly for numerical safety when H is near-singular
                H_reg = H - 1e-14 * np.eye(self.m)
                dy = np.linalg.solve(H_reg, -grad)
            except np.linalg.LinAlgError:
                # Fall back to gradient step if H is singular (all variables clamped)
                dy = grad

            # Ensure dy is an ascent direction for W.
            # (If H is very small, Newton step might be unreliable -- catch with LS.)
            if np.dot(dy, grad) < 0:
                # dy points the wrong way; use gradient direction instead
                dy = grad

            # Backtracking Armijo line search on the dual value W(y)
            W0       = self._dual_value(y, x_current, b, p0, q0, p, q, r0)
            armijo_c = cfg.dual_ls_alpha * np.dot(grad, dy)
            step     = 1.0

            for _ in range(cfg.dual_ls_max_iter):
                y_new     = np.maximum(0.0, y + step * dy)
                x_new     = self._primal_from_dual(y_new, alpha_k, beta_k, p0, q0, p, q)
                W_new     = self._dual_value(y_new, x_new, b, p0, q0, p, q, r0)
                if W_new >= W0 + step * armijo_c:
                    break
                step *= cfg.dual_ls_rho
            else:
                # Line search exhausted -- accept small step anyway
                pass

            y         = np.maximum(0.0, y + step * dy)
            x_current = self._primal_from_dual(y, alpha_k, beta_k, p0, q0, p, q)

            if it == cfg.dual_max_iter - 1:
                g_fin = np.linalg.norm(
                    self._dual_grad_hess(y, x_current, b, p, q, p0, q0, alpha_k, beta_k)[0]
                )
                print(
                    f"[MMA] Warning: dual Newton did not converge after {cfg.dual_max_iter} iterations. "
                    f"||g|| = {g_fin:.3e}  (tol = {cfg.dual_tol:.1e})"
                )

        return x_current

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def step(
        self,
        x0: np.ndarray,
        f0: float,
        df0_dx: np.ndarray | None,
        x_min: np.ndarray | None = None,
        x_max: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Perform one MMA outer iteration.

        Args:
            x0:     current design variables  (n,)
            f0:     objective value f_0(x0)
            df0_dx: objective gradient df_0/dx  (n,)
            x_min:  optional per-iteration lower bounds (clipped to low_bnd)
            x_max:  optional per-iteration upper bounds (clipped to up_bnd)

        Returns:
            x_new: updated design variables  (n,)
        """
        x_k = np.asarray(x0, dtype=float)
        self._set_bounds(x_k, x_min, x_max)
        self._update_asymptotes(x_k, self.x_km1, self.x_km2)
        alpha_k, beta_k = self._compute_move_limits(x_k)
        x_new = self._solve_subproblem(x_k, f0, df0_dx, alpha_k, beta_k)
        self.x_km2 = self.x_km1
        self.x_km1 = x_k.copy()
        return x_new