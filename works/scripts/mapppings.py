import numpy as np
import matplotlib.pyplot as plt


def H_mapping(phi, alpha, beta, V_f, rho_min=1e-3):
    r"""
    Smooth Heaviside mapping used in level_set_to_density.

    .. math::
        \mathcal{H}(\phi, \alpha, \beta, \gamma)
    """
    gamma = (alpha / V_f) - 1.0
    denom = 1.0 + gamma * np.exp(-beta * phi)
    return np.maximum(alpha / denom, rho_min)


# Grid setup
x = np.linspace(-2.0, 2.0, 240)
y = np.linspace(-2.0, 2.0, 240)
X, Y = np.meshgrid(x, y)
DOMAIN_AREA = (x.max() - x.min()) * (y.max() - y.min())


def get_square_phi(center, side, width=0.12):
    r"""
    Return a normalized level-set for a square with a narrow transition zone.
    """
    d = np.maximum(np.abs(X - center[0]), np.abs(Y - center[1])) - side / 2.0
    phi = -d / width
    return np.clip(phi, -1.0, 1.0)


def generate_double_square_phi(vol_frac, centers=((-0.8, 0.0), (0.8, 0.0))):
    r"""
    Build a two-square level-set field. The side length controls total volume.
    """
    square_area = max(vol_frac * DOMAIN_AREA / len(centers), 1e-8)
    side = np.sqrt(square_area)
    phis = [get_square_phi(center, side) for center in centers]
    return np.maximum.reduce(phis)


def alpha_sweep(V_f):
    r"""
    Generate a small alpha sweep from V_f + eps up to 1.0.
    """
    eps_list = [1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2]
    alphas = [V_f + eps for eps in eps_list if V_f + eps < 1.0]
    tail_start = max(V_f + 0.02, alphas[-1] if alphas else V_f + 1.0e-4)
    tail = np.linspace(tail_start, 1.0, 6)
    alphas = np.unique(np.clip(np.concatenate([alphas, tail]), V_f + 1.0e-6, 1.0))
    return alphas


def volume_fraction_from_alpha(phi, alpha, beta, V_f):
    r"""
    Compute the effective volume fraction for a given alpha.
    """
    rho = H_mapping(phi, alpha=alpha, beta=beta, V_f=V_f)
    return float(np.mean(rho))


def main():
    beta = 10.0
    vol_fracs = [0.2, 0.3, 0.4]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    fig, ax = plt.subplots(figsize=(8.5, 6.0))

    for V_f, color in zip(vol_fracs, colors):
        phi = generate_double_square_phi(V_f)
        alphas = alpha_sweep(V_f)
        vfracs = [volume_fraction_from_alpha(phi, alpha=a, beta=beta, V_f=V_f) for a in alphas]

        ax.plot(
            alphas,
            vfracs,
            color=color,
            linewidth=2.4,
            marker='o',
            markersize=4,
            label=f'$V_f = {V_f}$',
        )

        idx = int(np.argmin(np.abs(np.array(vfracs) - V_f)))
        ax.plot(alphas[idx], vfracs[idx], marker='s', color=color, markersize=6, zorder=5)
        ax.hlines(V_f, xmin=V_f, xmax=1.0, colors=color, linestyles=':', linewidth=1.3, alpha=0.7)

    ax.set_title(r'level_set_to_density: $V(\alpha)$ Crosspoint', fontsize=15, pad=12)
    ax.set_xlabel(r'\alpha', fontsize=13)
    ax.set_ylabel(r'Effective Volume Fraction $V(\alpha)$', fontsize=13)
    ax.set_xlim(0.1, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='lower right', frameon=True, fontsize=11)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
