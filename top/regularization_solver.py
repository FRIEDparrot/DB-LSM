import dolfinx
from dolfinx import fem, mesh, default_scalar_type
import ufl

from cellgen import strain
from cellgen.mechanics import stress_e
from cellgen.utils import min_mesh_size
from cellgen.utils.hilbertian_calculus import Hilbertian_product, Hilbertian_norm
from dolfinx.fem.petsc import LinearProblem

def shape_derivative_density(u, lmbda, mu, gamma1, rho, d=2):
    """
    Compute the scalar shape derivative density  v  on ∂Ω :

    v = A ε(u) : ε(u)  -  γ₁ ρ u·u      on  Γ_N
    v = -A ε(u) : ε(u)                   on  Γ_D

    :param u:
    :param gamma1:
    :param rho:
    :param lmbda:
    :param mu:
    :param d:
    :return:
    """
    epsilon = strain(u)
    sigma = stress_e(mu, lmbda, epsilon=epsilon)
    sigma_eps =  ufl.inner(sigma, epsilon)
    v_N = sigma_eps - gamma1 * rho * ufl.inner(u, u)
    v_D = -sigma_eps
    return v_N, v_D


def compute_a(msh: mesh.Mesh, c=1.0):
    h_min = min_mesh_size(msh)
    return (c * h_min) ** 2

def compute_Vstar(
    domain,
    V_scalar,          # scalar H^1 function space for velocity
    v_N,               # UFL expr: shape deriv density on Γ_N
    v_D,               # UFL expr: shape deriv density on Γ_D
    eta,               # float: Lagrange multiplier for volume
    a_param,           # float: diffusion parameter  (from compute_a_from_mesh)
    ds_N,              # ufl.Measure for Γ_N
    ds_D,              # ufl.Measure for Γ_D
    bcs=None,          # DirichletBCs where velocity must be zero
):
    """
    Solve the Riesz lift problem (eq 2.1.5):

        ∫_D  a ∇V̄·∇X  +  V̄ X  dx
            =  ∫_{Γ_N}  X (-v_N + η) ds  +  ∫_{Γ_D}  X (-v_D + η) ds
        ∀ X ∈ H^1(D)

    Then normalize:
        V* = -V̄ / ||V̄||_{H^1}

    Parameters
    ----------
    domain    : dolfinx.mesh.Mesh
    V_scalar  : dolfinx scalar FunctionSpace  (CG1 recommended)
    v_N, v_D  : UFL shape derivative densities (from shape_derivative_density)
    eta       : float  (volume Lagrange multiplier)
    a_param   : float  (diffusion coefficient)
    ds_N, ds_D: ufl boundary measures for Γ_N, Γ_D
    bcs       : list of DirichletBC (zero velocity at fixed boundaries)

    Returns
    -------
    Vstar : dolfinx.fem.Function  (normalized optimal velocity field)
    Vbar  : dolfinx.fem.Function  (un-normalized Riesz lift)
    """
    a_c  = fem.Constant(domain, default_scalar_type(a_param))
    eta_c = fem.Constant(domain, default_scalar_type(eta))

    V_bar = ufl.TrialFunction(V_scalar)
    X     = ufl.TestFunction(V_scalar)

    # ── Bilinear form: Hilbertian inner product ──────────────────────────
    bilinear = Hilbertian_product(a=a_c, u=V_bar, w=X)

    # ── Linear form: boundary shape derivative ───────────────────────────
    # ( -v + η ) on each boundary part
    linear = (
          ufl.inner(-v_N + eta_c, X) * ds_N
        + ufl.inner(-v_D + eta_c, X) * ds_D
    )

    # ── Solve ─────────────────────────────────────────────────────────────
    problem = LinearProblem(
        bilinear, linear,
        bcs=bcs or [],
        petsc_options={"ksp_type": "cg", "pc_type": "hypre"},
    )
    Vbar = problem.solve()
    Vbar.name = "Vbar"

    # ── Normalize: V* = -V̄ / ||V̄||_{H^1}  (eq 2.1.6) ───────────────────
    norm = Hilbertian_norm(a_c, Vbar)

    Vstar = fem.Function(V_scalar)
    Vstar.name = "Vstar"

    if norm > 1e-14:                      # guard against zero gradient
        Vstar.x.array[:] = -Vbar.x.array / norm
    else:
        Vstar.x.array[:] = 0.0

    return Vstar, Vbar