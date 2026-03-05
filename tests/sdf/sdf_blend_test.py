import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage import measure
from cellgen.sdf import blend_sdf,min_blend_diameter
from cellgen.sdf.comm2d import circle, rectangle_cornor
import matplotlib.pyplot as plt 



# -----------------------------
# Main test
# -----------------------------
def main():
    # Grid
    n = 20
    L = 10.0
    x = np.linspace(-L, L, n)
    y = np.linspace(-L, L, n)
    X, Y = np.meshgrid(x, y)
    
    coords = np.stack([X.flatten(), Y.flatten()], axis=-1)
    # Base SDFs (intentionally non-overlapping initially)
    sdf1 = circle(coords, center=(0.0, 0.0), radius=4.0).reshape(n, n)
    sdf2 = rectangle_cornor(coords, corner=(-10, -10), size=(8.0, 8.0)).reshape(n, n)
    
    # Blend steps
    ts = np.linspace(0.0, 1.0, 10)

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()

    for ax, t in zip(axes, ts):
        sdf_blend = blend_sdf(sdf1, sdf2, t)

        # Plot zero-level set (marching squares)
        contours = measure.find_contours(sdf_blend, level=0.0)

        ax.imshow(
            sdf_blend,
            extent=[-L, L, -L, L],
            origin="lower",
            cmap="coolwarm",
            alpha=0.7,
        )

        for c in contours:
            ax.plot(
                np.interp(c[:, 1], np.arange(n), x),
                np.interp(c[:, 0], np.arange(n), y),
                'k',
                linewidth=2
            )
            ax.text(0,0, f"min sdf: {sdf_blend.min():.2f}", color='black')
        ax.set_title(f"t = {t:.2f}")
        ax.set_aspect("equal")
        ax.axis("off")

    plt.suptitle("Cubic SDF Blend: Circle → Square", fontsize=14)
    plt.tight_layout()
    plt.show()
    
    print("min blend diameter:", min_blend_diameter(sdf1, sdf2))


if __name__ == "__main__":
    main()