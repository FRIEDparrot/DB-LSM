"""
Validation: nucleation field evolution over 60 OC iterations (no nucleation applied).

Saves per-iteration fields to XDMF:
  - out/density.xdmf       : rho_e(t)
  - out/dTJ.xdmf           : d_T J(t)
  - out/nucleation_F.xdmf  : F_e(t)   (< 0 => nucleation beneficial)
  - out/convergence.csv    : J_tot, lambda, delta_rho per iteration
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import ufl
from dolfinx import fem
from dolfinx.io import XDMFFile
from mpi4py import MPI

from cellgen.benchmarks import initialize_mbb_beam_example
from cellgen.mechanics import strain, stress_e
from cellgen.utils import solve_linear_problem, element_volumes
from cellgen.optim.oc import optimization_criteria

matplotlib.use("Agg")
os.makedirs("out", exist_ok=True)
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ── Config ─────────────────────────────────────────────────────────────────────
PENALTY  = 3.0
RHO_MIN  = 1e-3
VOL_FRAC = 0.5
N_ITER   = 60
ZETA     = 0.2
KAPPA    = 1.2

# ── Problem setup ──────────────────────────────────────────────────────────────
mat, msh, V1, V2, phi0, bcs, ds_load = initialize_mbb_beam_example(
    L=3.0, H=1.0, elx=150, ely=50,
)
V_rho     = fem.functionspace(msh, ("DG", 0))
rho       = fem.Function(V_rho, name="density")
rho.x.array[:] = VOL_FRAC
elem_vols = element_volumes(msh=msh)

# Pre-allocate reusable DG0 material functions (avoid re-creating each iter)
mu_fn  = fem.Function(V_rho)
lm_fn  = fem.Function(V_rho)
F_fn   = fem.Function(V_rho, name="F_nucleation")
dTJ_fn = fem.Function(V_rho, name="dT_J")

traction = fem.Constant(msh, np.array([0.0, -1.0e6]))   # 1 MPa downward

# ── Helpers ────────────────────────────────────────────────────────────────────
def update_material(rho_arr: np.ndarray):
    """Modified SIMP: E_e = rho_min + (1 - rho_min) * rho^p."""
    rho_p = RHO_MIN + (1.0 - RHO_MIN) * rho_arr ** PENALTY
    mu_fn.x.array[:] = mat.mu    * rho_p
    lm_fn.x.array[:] = mat.lmbda * rho_p


def solve_u() -> fem.Function:
    u = ufl.TrialFunction(V2)
    v = ufl.TestFunction(V2)
    a    = ufl.inner(stress_e(mu_fn, lm_fn, strain(u)), strain(v)) * ufl.dx
    L_fe = ufl.inner(traction, v) * ds_load
    u_h  = fem.Function(V2)
    solve_linear_problem(a, L_fe, u_h, bcs=bcs)
    return u_h


def compute_fields(rho_arr: np.ndarray, u_h: fem.Function):
    """
    Returns:
        dJ_drho  : volume-normalised sensitivity (always <= 0)
        J_avg    : penalised SED per unit volume  (J_cell / V_e)
        J_tot    : total compliance (sum of J_cell)
    """
    # d(rho_p)/d(rho) for modified SIMP
    drho_p_drho = PENALTY * (1.0 - RHO_MIN) * rho_arr ** (PENALTY - 1.0)

    eps_u  = strain(u_h)
    sig_u  = stress_e(mu_fn, lm_fn, eps_u)          # uses current mu_fn, lm_fn

    v_dg   = ufl.TestFunction(V_rho)
    J_cell = fem.assemble_vector(
        fem.form(ufl.inner(sig_u, eps_u) * v_dg * ufl.dx)
    ).array.copy()

    J_avg   = J_cell / elem_vols                    # penalised SED [Pa]
    J_tot   = float(J_cell.sum())
    dJ_drho = -drho_p_drho * J_avg                  # always <= 0

    return dJ_drho, J_avg, J_tot


# ── Open XDMF files (written once, appended each iteration) ───────────────────
xdmf_rho = XDMFFile(msh.comm, "out/density.xdmf",      "w")
xdmf_rho.write_mesh(msh)

# ── OC loop ────────────────────────────────────────────────────────────────────
log = []   # (it, J_tot, lambda_oc, delta_rho)

print(f"Running {N_ITER} OC iterations  (MBB beam, vf={VOL_FRAC}, asymptotic OC)")
print(f"{'iter':>5}  {'J':>12}  {'lambda':>12}  {'Δρ':>10}")

lambda_oc = None
dJ_drho   = None
J_avg     = None

for it in range(N_ITER):
    rho_arr = rho.x.array.copy()
    update_material(rho_arr)

    u_h               = solve_u()
    dJ_drho, J_avg, J_tot = compute_fields(rho_arr, u_h)

    lambda_oc = optimization_criteria(
        rho=rho_arr,
        dc_drho=dJ_drho,
        elem_vols=elem_vols,
        vol_frac=VOL_FRAC,
        zeta=ZETA,
        method="asymptotic",
    )

    # OC update (asymptotic lambda, reproduce update rule)
    B_k     = np.maximum(-dJ_drho / lambda_oc, 1e-20)
    lo      = np.maximum(RHO_MIN, rho_arr * (1.0 - ZETA))
    hi      = np.minimum(1.0,     rho_arr * (1.0 + ZETA))
    rho_new = np.clip(rho_arr * np.sqrt(B_k), lo, hi)
    delta   = float(np.max(np.abs(rho_new - rho_arr)))
    rho.x.array[:] = rho_new

    # Nucleation field: F_e = kappa * d_T J - lambda
    # d_T J = -(rho/p) * dJ_drho  (with volume-normalised sensitivity)
    dTJ_fn.x.array[:] = -(rho_arr / PENALTY) * dJ_drho     # always > 0
    F_fn.x.array[:]   = KAPPA * dTJ_fn.x.array - lambda_oc  # < 0 => nucleate

    # Write fields at time = iteration index
    t = float(it)
    xdmf_rho.write_function(rho,    t)
    xdmf_rho.write_function(dTJ_fn, t)
    xdmf_rho.write_function(F_fn,     t)

    log.append((it + 1, J_tot, lambda_oc, delta))
    print(f"{it+1:5d}  {J_tot:12.4e}  {lambda_oc:12.4e}  {delta:10.4e}")

    if delta < 1e-4:
        print("  Converged.")
        break

xdmf_rho.close()

# Save convergence log
log_arr = np.array(log)
np.savetxt("out/convergence.csv", log_arr,
           header="iter, J_tot, lambda_oc, delta_rho",
           delimiter=",", fmt=["%.0f", "%.6e", "%.6e", "%.6e"])
print("\nXDMF fields  → out/{density,dTJ,nucleation_F}.xdmf")
print("Convergence  → out/convergence.csv")

# ── Final-iteration summary plot ───────────────────────────────────────────────
# Cell midpoints for scatter
geom  = msh.geometry.x
dofmap = msh.geometry.dofmap
midpts = np.array([geom[dofmap[i]].mean(axis=0)[:2]
                   for i in range(dofmap.shape[0])])
xm, ym = midpts[:, 0], midpts[:, 1]

fig, axes = plt.subplots(1, 3, figsize=(20, 4), dpi=130)
fig.suptitle(
    f"MBB Beam — Nucleation field at iter {int(log_arr[-1,0])}  "
    f"(λ = {lambda_oc:.3e})",
    fontsize=11
)

sc0 = axes[0].scatter(xm, ym, c=rho.x.array,    cmap="gray_r",
                      s=1.5, vmin=0, vmax=1, rasterized=True)
axes[0].set_aspect("equal"); axes[0].set_title(r"Density $\rho_e$")
axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
plt.colorbar(sc0, ax=axes[0], fraction=0.03)

sc1 = axes[1].scatter(xm, ym, c=dTJ_fn.x.array, cmap="YlOrRd",
                      s=1.5, rasterized=True)
axes[1].set_aspect("equal")
axes[1].set_title(r"$d_T J = -\frac{\rho_e}{p}\,\frac{\partial J}{\partial\rho_e}$")
axes[1].set_xlabel("x")
plt.colorbar(sc1, ax=axes[1], fraction=0.03)

vmax = np.percentile(np.abs(F_fn.x.array), 99)
norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
sc2 = axes[2].scatter(xm, ym, c=F_fn.x.array,   cmap="RdBu_r",
                      norm=norm, s=1.5, rasterized=True)
axes[2].set_aspect("equal")
axes[2].set_title(r"$\mathcal{F}_e = \kappa\,d_T J - \lambda$"
                  "\n(blue < 0 → nucleation sites)")
axes[2].set_xlabel("x")
plt.colorbar(sc2, ax=axes[2], fraction=0.03)

plt.tight_layout()
plt.savefig("out/nucleation_field_final.png", bbox_inches="tight")
print("Final plot   → out/nucleation_field_final.png")

# ── J convergence curve ────────────────────────────────────────────────────────
fig2, ax = plt.subplots(figsize=(7, 4), dpi=120)
ax.plot(log_arr[:, 0], log_arr[:, 1], lw=1.8, color="steelblue")
ax.set_xlabel("Iteration"); ax.set_ylabel("Compliance J")
ax.set_title("MBB Beam — OC convergence"); ax.grid(True, alpha=0.3)
fig2.tight_layout()
fig2.savefig("out/convergence.png", bbox_inches="tight")
print("J curve      → out/convergence.png")