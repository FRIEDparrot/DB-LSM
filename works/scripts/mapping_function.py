import numpy as np
import matplotlib.pyplot as plt


def H_func(phi, alpha, beta, V_f, rho_min=1e-3):
    r"""
    Calculates the Heaviside projection mapping.

    Parameters:
    - phi: Array of design variable values (usually -1 to 1 or 0 to 1)
    - alpha: Maximum value (usually 1.0 or close to it)
    - beta: Steepness parameter
    - V_f: Volume fraction (threshold determinant)
    - rho_min: Minimum density value to avoid singularity
    """
    # Calculate gamma based on the provided formula
    # gamma = (alpha / V_f) - 1
    # Check for division by zero or invalid V_f just in case
    if V_f <= 0:
        raise ValueError("V_f must be > 0")

    gamma = (alpha / V_f) - 1

    # Calculate the logistic part
    # We use np.exp and clip to avoid overflow warnings for large beta*phi
    exponent = np.clip(-beta * phi, -500, 500)
    logistic = alpha * (1 / (1 + gamma * np.exp(exponent)))

    # Apply the max function element-wise
    return np.maximum(logistic, rho_min)

def main():
    # --- Configuration ---
    phi = np.linspace(-1, 1, 500)  # Assuming phi is normalized -1 to 1
    alpha = 0.6
    rho_min = 0.0

    # Setup the figure - only using one plot as requested
    fig, ax = plt.subplots(figsize=(8, 6))

    # --- Plot: Varying V_f (Fixed Beta) ---
    beta_fixed = 10
    V_f_list = [0.1, 0.3, 0.5]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for i, vf in enumerate(V_f_list):
        h_values = H_func(phi, alpha, beta_fixed, vf, rho_min)
        ax.plot(phi, h_values, linewidth=2.5, color=colors[i], label=f'$V_f = {vf}$')

        # Add reference dot at (0, V_f)
        ax.plot(0, vf, marker='o', color=colors[i], markersize=8, zorder=5)
        # Add horizontal reference line up to the y-axis
        ax.hlines(y=vf, xmin=-1, xmax=0, linestyle=':', color=colors[i], alpha=0.8, linewidth=1.5)

    # Add vertical reference line at phi = 0
    ax.vlines(x=0, ymin=0, ymax=max(V_f_list) + 0.1, linestyle='--', color='gray', alpha=0.7, linewidth=1.5)

    ax.set_title('Volume Constraint Mapping Function', fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel(r'Level Set Function $\phi$', fontsize=14)
    ax.set_ylabel(r'Projected Value $\mathcal{H}$', fontsize=14)

    ax.set_xlim([-1, 1])
    ax.set_ylim([0, alpha + 0.05])

    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='lower right', frameon=True, fontsize=12, shadow=True)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()