import numpy as np
import matplotlib.pyplot as plt
import os

os.chdir(os.path.dirname(__file__))

# ── Shared parameters ─────────────────────────────────────────────────────────
V_f     = 0.4
beta    = 10
phi     = np.linspace(-1, 1, 800)

cases = [
    {"alpha": V_f,        "label": r"$\alpha = V_f$",                        "ls": "--",  "color": "#d62728"},
    {"alpha": V_f + 0.01, "label": r"$\alpha = V_f + 0.01$",                 "ls": "-.",  "color": "#ff7f0e"},
    {"alpha": V_f + 0.05, "label": r"$\alpha = V_f + \delta,\ \delta=0.05$", "ls": "-",   "color": "#1f77b4"},
]


def dH_dalpha(phi, alpha, beta, V_f):
    """
    dH/dalpha = (1 - exp(-beta*phi)) / (1 + gamma*exp(-beta*phi))^2
    Returns zero for the degenerate case alpha == V_f.
    """
    if abs(alpha - V_f) < 1e-12:
        return np.zeros_like(phi)
    gamma    = alpha / V_f - 1.0
    exponent = np.clip(-beta * phi, -500, 500)
    exp_term = np.exp(exponent)
    return (1.0 - exp_term) / (1.0 + gamma * exp_term) ** 2


# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))

for c in cases:
    dh = dH_dalpha(phi, c["alpha"], beta, V_f)
    ax.plot(phi, dh, lw=2.5, ls=c["ls"], color=c["color"], label=c["label"])

    # Mark value at phi = 0
    dh_at_0 = dH_dalpha(np.array([0.0]), c["alpha"], beta, V_f)[0]
    ax.plot(0, dh_at_0, marker="o", color=c["color"], markersize=7, zorder=5)

# Reference lines
ax.hlines(0, xmin=-1, xmax=1,
          linestyle="--", color="gray", alpha=0.5, linewidth=1.2)
ax.vlines(0, ymin=-2.5, ymax=1.2,
          linestyle="--", color="gray", alpha=0.4, linewidth=1.2)

# Sign-region shading
ax.fill_betweenx([-2.5, 1.2], -1, 0, alpha=0.04, color="red")
ax.fill_betweenx([-2.5, 1.2],  0, 1, alpha=0.04, color="green")
ax.text(-0.95,  1.07, r"$\phi < 0$:  $\partial\mathcal{H}/\partial\alpha < 0$",
        fontsize=9, color="#c0392b", style="italic")
ax.text( 0.05,  1.07, r"$\phi > 0$:  $\partial\mathcal{H}/\partial\alpha > 0$",
        fontsize=9, color="#27ae60", style="italic")

ax.set_xlim([-1, 1])
ax.set_ylim([-2.5, 1.2])
ax.set_xlabel(r"Level-set function $\phi$", fontsize=13)
ax.set_ylabel(r"$\partial\mathcal{H}/\partial\alpha$", fontsize=13)
ax.set_title(
    r"Derivative of Mapping Function w.r.t. $\alpha$",
    fontsize=13, fontweight="bold", pad=10
)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="lower right", fontsize=11, frameon=True, shadow=True)

plt.tight_layout()
plt.savefig("results/Alpha_Sensitivity_Plot.png", bbox_inches="tight", dpi=300)
plt.show()
print("Saved: Alpha_Sensitivity_Plot.pdf / .png")
