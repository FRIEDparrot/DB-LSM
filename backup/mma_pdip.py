import numpy as np
import scipy

# initialize dual variable as 0 and optimize using projected gradient descent.
Lmbda = np.ones(self.m, dtype=float)
x_current = self._compute_next_xk(Lmbda, alpha, beta, p0, q0, p, q)
if self.m == 0:
    # just take 1 step instead
    return x_current

# initialize x
x_current = 0.5 * (alpha + beta)

eps = 1.0
#  in that case we often only need 3-5 outer iterations
for outer_iter in range(cfg.max_subproblem_iter) and eps > cfg.pdip_tol:
    # region initialization of lagrangian multipliers
    y = ones_m
    z = 1.0  # z is a constant
    xi = np.maximum(ones_n * (alpha - x_current), ones_n)
    eta = np.maximum(ones_n * (x_current - beta), ones_n)
    mu = ones_m
    zeta = ones_m
    eps = 1.0 * 0.1 ** outer_iter
    # endregion

    # region pre-computations
    ones_m = np.ones(self.m)
    ones_n = np.ones(self.n)
    nom_u = np.maximum(self.U - x_current, 1e-12)  # ensure the residual > 0
    nom_l = np.maximum(x_current - self.L, 1e-12)  #
    nom_alpha = np.maximum(alpha - x_current, 1e-12)
    nom_beta = np.maximum(x_current - beta, 1e-12)
    s = ones_m  # slack variable for constraint violation

    denom_u = 1 / nom_u
    denom_l = 1 / nom_l
    denom_alpha = 1 / nom_alpha
    denom_beta = 1 / nom_beta

    p_ast = p0 + (Lmbda @ p if Lmbda.size else 0.0)
    q_ast = q0 + (Lmbda @ q if Lmbda.size else 0.0)
    # endregion

    # region ====== Newton Search Direction Computation ========
    # get the variational of x, y, z
    for newton_iter in range(200):
        # region ====== Residual-Computation =========
        L_x = p_ast * denom_u ** 2 - q_ast * denom_l ** 2 - xi + eta
        L_y = c + d * y - Lmbda - mu
        L_z = a0 - Lmbda @ a - zeta
        L_Lmd = p * denom_u + q * denom_l - a * z - y - b + s

        # for xi, eta and mu, zeta, include the variables
        L_xi = xi * (alpha - x_current)
        L_eta = eta * (x_current - beta)
        L_mu = mu * y
        L_zeta = zeta * z
        L_s = Lmbda * s  # slack variable

        R = np.concatenate([
            L_x.flatten(), L_y.flatten(), L_z.flatten(),
            L_Lmd.flatten(), L_xi.flatten(), L_eta.flatten(),
            L_mu.flatten(), L_zeta.flatten(), L_s.flatten()
        ])
        max_residual = np.max(np.abs(R))
        if R < cfg.pdip_tol:
            break
        # endregion

        delta_x = p_ast / denom_u ** 2 - q_ast / denom_l ** 2 - eps * denom_alpha + eps * denom_beta
        delta_y = c + np.dot(d, y) - Lmbda - eps / y
        delta_z = a0 - np.dot(Lmbda, a) - eps / z
        delta_Lmd = p * denom_u + q * denom_l - a * z - y - b - s - eps / Lmbda

        # Jacobian matrix for g
        G = np.diag(denom_alpha ** 2 * p - denom_beta ** 2 * q)

    # endregion
    x_current = self._compute_next_xk(Lmbda, alpha, beta, p0, q0, p, q)

    if outer_iter == cfg.max_subproblem_iter - 1:
        warnings.warn(f"Dual optimization failed to converge, gradient norm is {np.linalg.norm(grad):.4e}.")

return x_current