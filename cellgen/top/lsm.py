import numpy as np
from dolfinx import mesh, fem
from dolfinx.fem import assemble_scalar
from typing import Any
from dolfinx.fem.petsc import LinearProblem
import ufl

from cellgen.utils import (
    solve_linear_problem,
    Hilbertian_norm,
    dirac_delta_cp,
    volume_fraction_phi
)

"""
Level Set Optimization functions
Including : 

1. compute_velocity_field: Compute the normal velocity field for level-set update based on the shape derivative and volume constraint.
2. update_level_set: Update the level set function using the computed velocity field and an optional additional term (e.g., regularization).

"""

def compute_velocity_field(
    *,
    phi: fem.Function,
    beta: fem.Function,
    msh: mesh.Mesh,
    V_phi: fem.FunctionSpace,
    h_min: float,
    Delta: float,
    mu_lsm: float,
    target_volume: float,
    volume_penalty: float,
    use_hilbertian_extension: bool,
    bcs: list | None,
    elem_mask: np.ndarray | None = None,
) -> fem.Function:
    r"""Compute normal velocity field V_n for level-set update.

    .. math::
        \int_{\overline{D}} \mu^{2}(x) V_{n}(x) \Psi(x) d \Omega  = -  \int_{\overline{D}} (\beta (u, w, \Phi) + \lambda_{+}) \delta(\Phi) \Psi(x) d \Omega

    where the :math:`\lambda` is computed by :

    .. math::
        \lambda = - \frac{\int_{\overline{D}} \mu^{-2}(x) \beta_{J}(u, w, \Phi) \delta(\Phi) |\nabla \Phi| d\Omega}{\int_{\overline{D}} \mu^{-2}(x) \delta(\Phi) |\nabla \Phi| d \Omega}

    The above can be simplified to the following expression :

    .. math::
        V_{n}(x) = - \mu^{-2} (\lambda_{lsm} + \beta(x))

    or in weak form:

    .. math::
        \int \mu^{2} V_{n} \Psi(x) d \Omega
        = \int - (\beta + \lambda) \delta (\Phi) \Psi d \Omega

    .. note:: Space of sensitivity

        :math:`\beta` can be either in CG1 space and DG0 space

    Parameters mirror the class-based implementation so other modules can
    reuse the velocity construction without duplicating logic.
    """
    # TODO : remove this after running all cases  
    assert elem_mask is not None, "elem_mask is required for volume fraction calculation in compute_velocity_field"
    mu_lsm_const = fem.Constant(msh, mu_lsm)

    grad_phi = ufl.grad(phi)
    nom_grad_phi = ufl.sqrt(ufl.inner(grad_phi, grad_phi) + 1e-8)
    delta_phi = dirac_delta_cp(phi, Delta)

    lmbda_lsm_num = assemble_scalar(fem.form((1.0 / mu_lsm_const**2) * beta * delta_phi * nom_grad_phi * ufl.dx))
    lmbda_lsm_den = assemble_scalar(fem.form((1.0 / mu_lsm_const**2) * delta_phi * nom_grad_phi * ufl.dx))
    lmbda_lsm = - lmbda_lsm_num / (lmbda_lsm_den + 1e-8**2)

    # not use the volume fraction here and its inaccutate, compute another ouside 
    vol_frac = volume_fraction_phi(msh, phi, elem_mask=elem_mask)
    vol_error = vol_frac - target_volume
    volume_correction = (volume_penalty * (abs(lmbda_lsm) + 1e-8) * vol_error)
    lmbda_lsm = lmbda_lsm + volume_correction
    if vol_error > 0.05 and abs(volume_correction/lmbda_lsm) < 0.25:
        print("Warning: Large volume error detected (vol_frac = {:.3f}, target = {:.3f}). Consider increasing volume_penalty.".format(vol_frac, target_volume))
        print("Volume Penalty:", volume_penalty)
    if vol_frac < target_volume:
        lmbda_lsm = 0.0

    if use_hilbertian_extension:
        V_sol = solve_hilbertian_velocity(
            V1=V_phi,
            a_diff=1.0 * h_min ** 2,
            beta=beta,
            lmbda=lmbda_lsm,
            delta_phi=delta_phi,
            bcs=bcs,
        )
        return V_sol
    else:
        V_n = ufl.TrialFunction(V_phi)
        psi = ufl.TestFunction(V_phi)
        a = ufl.inner(mu_lsm_const ** 2 * V_n, psi) * ufl.dx
        L = - ufl.inner((beta + lmbda_lsm) * delta_phi, psi) * ufl.dx
        V_sol = fem.Function(V_phi)
        solve_linear_problem(a, L, V_sol, bcs=bcs or [])
        return V_sol


def update_level_set(
        phi0: fem.Function,
        V_n: fem.Function,
        w: float = 0.0,
        g: fem.Function = None,
        dt: float = 1e-5,
) -> fem.Function:
    r"""
    Spread the velocity field defined on the level set to the entire domain.
    This function solves the Hamilton-Jacobi equation for level set update.

    .. math::
        \frac{ \partial \Phi }{ \partial t } = V_{n}(x) \left| \nabla \Phi \right| - w \circ g(x)

    boundary conditions:
        NO BOUNDARY CONDITIONS APPLIED here, SINCE V_n = 0 should be enforced by
            compute_velocity_function method on fixed dofs.

    :param phi0: Initial level set function.
    :param V_n: Velocity field on the level set.
    :param w: Weight for the additional term g (if any).
    :param g: Additional term for level set update (e.g., regularization, user-defined field).
    :param dt: Time step.
    :return: Updated level set function.
    """
    V = phi0.function_space
    phi_new = fem.Function(V)
    nom_grad_phi = ufl.sqrt(ufl.inner(ufl.grad(phi0), ufl.grad(phi0)) + 1e-10)

    if g is None:
        g = fem.Function(V)
        g.x.array[:] = 0.0

    expr_update = phi0 + dt * (V_n * nom_grad_phi + w * g)
    phi_new.interpolate(fem.Expression(expr_update, V.element.interpolation_points))
    return phi_new

def solve_hilbertian_velocity(
    V1: fem.FunctionSpace,
    a_diff: float | fem.Constant,
    beta: fem.Function,
    lmbda: float,
    delta_phi: Any,
    bcs: list[fem.DirichletBC] | None = None,
    normalize: bool = True,
) -> fem.Function:
    r"""
    Solve for the Hilbertian-regularized velocity extension :math:`V^*`.

    **Mathematical background**

    Instead of the standard mass-matrix formulation

    .. math::
        \int_D \mu^2 V_n \psi \, dx
        = -\int_D (\beta + \lambda)\,\delta(\Phi)\,\psi \, dx,

    the Hilbertian method replaces the LHS with the :math:`H^1(D)` inner product,
    yielding the reaction-diffusion weak problem: find
    :math:`\bar V \in H^1(D)` s.t.

    .. math::
        \underbrace{\int_D a\,\nabla\bar V \cdot \nabla X
        + \bar V\, X \, dx}_{\text{LHS: }(\bar V, X)_{H^1}}
        = \underbrace{-\int_D (\beta + \lambda)\,\delta(\Phi)\, X \, dx}_{\text{RHS}}
        \quad \forall X \in H^1(D).

    This is the weak form of the PDE

    .. math::
        -a\,\Delta \bar V + \bar V
        = -(\beta + \lambda)\,\delta(\Phi) \quad \text{in } D,

    where the diffusion coefficient :math:`a = (c \cdot h_{\min})^2` sets the
    characteristic smoothing length :math:`l = \sqrt{a}`.

    After solving, the velocity is normalized as:

    .. math::
        V^* = \frac{\bar V}{\|\bar V\|_{H^1}}.

    **Why this is better than the standard formulation**

    * Gains 2 derivatives in regularity (:math:`H^{s+2}` vs :math:`H^s`).
    * Mesh-independent convergence — no need to increase transport iterations
      with mesh refinement.
    * Smooth extension into the void region; no "void problem" where the velocity
      collapses to :math:`-\eta`.

    We note here the solution is performed in the V1 space.

    :param V1:        Scalar ``fem.FunctionSpace`` on the design domain :math:`D`.
    :param a_diff:    Diffusion coefficient :math:`a = (c \cdot h_{\min})^2`.
                      Pass either a plain ``float`` or a ``fem.Constant``.
    :param beta:      Shape derivative density :math:`\beta` (``fem.Function`` on ``V0``).
    :param lmbda:     Lagrange multiplier (volume constraint), scalar ``float``.
    :param delta_phi: UFL expression for the smeared Dirac delta
                      :math:`\delta(\Phi)` (e.g. from ``dirac_delta_cp``).
    :param bcs:       Optional list of Dirichlet BCs applied to the velocity.
                      Pass ``None`` (default) for a pure Neumann problem.
    :param normalize: If ``True`` (default), return :math:`V^* = -\bar V / \|\bar V\|_{H^1}`.
                      If ``False``, return the raw solution :math:`\bar V` (useful for
                      debugging or when the caller handles normalization).
    :return:          ``fem.Function`` on ``V0`` containing :math:`V^*`
                      (or :math:`\bar V` when ``normalize=False``).
    """
    if bcs is None:
        bcs = []

    # Ensure a_diff is a UFL-compatible scalar
    if isinstance(a_diff, (int, float)):
        a_diff = fem.Constant(V1.mesh, float(a_diff))

    V_bar = ufl.TrialFunction(V1)
    X = ufl.TestFunction(V1)

    # LHS: (V_bar, X)_{H^1} = int_D (a grad V_bar . grad X + V_bar X) dx
    a_form = (
        a_diff * ufl.inner(ufl.grad(V_bar), ufl.grad(X))
        + ufl.inner(V_bar, X)
    ) * ufl.dx

    # RHS: -int_D (beta + lmbda) * delta(phi) * X dx
    #   Note: |grad phi| is intentionally omitted here.  The smeared delta
    #   delta_phi already carries units of 1/length; the Hilbertian method
    #   does not require the |grad phi| surface-measure factor because the
    #   H^1 extension distributes the boundary information globally through
    #   the diffusion term.
    lmbda_const = fem.Constant(V1.mesh, float(lmbda))
    L_form = ufl.inner(-(beta + lmbda_const) * delta_phi, X) * ufl.dx

    # Solve the linear system
    V_bar_sol = fem.Function(V1)  # pre-allocate solution function 
    problem = LinearProblem(
        a_form,
        L_form,
        u=V_bar_sol,
        bcs=bcs,
        petsc_options_prefix="lsm_sens",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    )
    problem.solve()

    if not normalize:
        return V_bar_sol

    # Normalise: V* = -V_bar / ||V_bar||_{H^1}
    norm_val = Hilbertian_norm(a_diff, V_bar_sol)
    if norm_val < 1e-14:
        # Degenerate case — velocity is essentially zero; return as-is
        return V_bar_sol

    V_star = fem.Function(V1)
    V_star.x.array[:] = V_bar_sol.x.array / norm_val
    return V_star