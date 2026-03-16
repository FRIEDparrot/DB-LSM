import time

import pyvista as pv
from dolfinx import fem, plot
import numpy as np

from cellgen.top.density_levelset import normalize_levelset
from cellgen.top.lsm_density import (
    _rho_from_phi, _phi_from_rho,
    level_set_to_density, density_to_level_set,
)
from cellgen.utils import min_mesh_size
from cellgen.problems import initialize_cantilever_problem


# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------

def _plot_scalar_field(
    msh,
    values: np.ndarray,
    name: str,
    data_type: str = "point",
    cmap: str = "viridis",
    show_edges: bool = True,
):
    """Render one scalar field; blocks until the window is closed."""
    pv.set_plot_theme("document")
    grid = pv.UnstructuredGrid(*plot.vtk_mesh(msh))
    if data_type == "point":
        grid.point_data[name] = values
    else:
        grid.cell_data[name] = values

    plotter = pv.Plotter(window_size=[1200, 800])
    plotter.enable_anti_aliasing()
    plotter.add_mesh(
        grid,
        scalars=name,
        show_edges=show_edges,
        cmap=cmap,
        scalar_bar_args={"title": name, "fmt": "%.3f"},
    )
    plotter.add_axes()
    plotter.show(title=name)


# ---------------------------------------------------------------------------
# Test 0 – pure numpy: sign preservation through the roundtrip
# ---------------------------------------------------------------------------

def test_mapping_sign_preservation():
    """
    The only guarantee of _phi_from_rho( _rho_from_phi(phi) ) is that the
    *sign* of phi is preserved — i.e. material (phi < 0) stays material and
    void (phi > 0) stays void.  Magnitude recovery is NOT expected because:

      • rho_min clips all deep-void phi values to the same floor, so the
        inverse maps them all back to the same phi_lo, not their original value.
      • The clamp width in phi-space is O(1/beta * log(...)) which can easily
        be 0.2–0.5 for typical alpha/beta/V_f parameters.

    We therefore only assert sign(phi_recovered) == sign(phi_original),
    excluding a small band around phi=0 where the sigmoid transition means
    a tiny noise could flip the sign.
    """
    vol_frac = 0.3
    alpha    = 0.6
    beta     = 10.0
    rho_min  = 1e-3

    # Dense sweep of phi in (-1, 1), excluding the near-zero transition band
    phi_all = np.linspace(-1.0, 1.0, 1000)
    near_zero = np.abs(phi_all) < 0.05
    phi_test  = phi_all[~near_zero]

    rho_rt        = _rho_from_phi(phi_test, alpha=alpha, V_f=vol_frac,
                                   beta=beta, rho_min=rho_min, rho_max=1.0)
    phi_recovered = _phi_from_rho(rho_rt, alpha=alpha, V_f=vol_frac, beta=beta)

    sign_flips = np.sum(np.sign(phi_recovered) != np.sign(phi_test))
    flip_rate  = sign_flips / len(phi_test)
    print(f"Sign flips outside near-zero band: {sign_flips}/{len(phi_test)}  ({flip_rate*100:.2f}%)")
    assert flip_rate <  0.01, (
        f"Mapping flipped {sign_flips} signs ({flip_rate*100:.2f}%). "
        "Material/void topology is not preserved by the roundtrip."
    )

    # Monotonicity: rho must be non-decreasing in phi
    rho_mono = _rho_from_phi(phi_all, alpha=alpha, V_f=vol_frac,
                              beta=beta, rho_min=rho_min, rho_max=1.0)
    assert np.all(np.diff(rho_mono) >= 0), "rho_from_phi is not monotone in phi"

    print("test_mapping_sign_preservation  PASSED")


# ---------------------------------------------------------------------------
# Test 1 – forward pass: level-set → density
# ---------------------------------------------------------------------------

def test_lsm_to_density():
    mat, msh, V_phi, V2, phi0, bcs, ds_load = initialize_cantilever_problem()
    vol_frac = 0.3
    h_min    = min_mesh_size(msh)
    phi0     = normalize_levelset(phi0, h_min)

    V_rho = fem.functionspace(msh, ("DG", 0))

    t = time.time()
    rho, drho_dphi, meta = level_set_to_density(
        phi=phi0, V_rho=V_rho, vol_frac=vol_frac
    )
    print(f"level_set_to_density  elapsed: {time.time() - t:.3f} s")

    rho_vals = rho.x.array[:]
    print(
        f"rho  min={rho_vals.min():.4f}  max={rho_vals.max():.4f}  "
        f"mean={rho_vals.mean():.4f}  target={vol_frac:.4f}"
    )

    assert meta is not None, (
        "level_set_to_density returned meta=None (domain already saturated). "
        "Check the initial level-set."
    )
    assert abs(rho_vals.mean() - vol_frac) < 0.02, (
        f"Volume fraction mismatch: got {rho_vals.mean():.4f}, expected {vol_frac:.4f}"
    )
    assert np.all(drho_dphi.x.array[:] >= 0.0), "drho_dphi contains negative values"

    print("test_lsm_to_density  PASSED")

    # --- visual ---
    V_cg1   = fem.functionspace(msh, ("CG", 1))
    rho_vis = fem.Function(V_cg1)
    rho_vis.interpolate(rho)

    _plot_scalar_field(msh, phi0.x.array[:],      "phi (input level-set)",
                       data_type="point", cmap="coolwarm")
    _plot_scalar_field(msh, rho_vis.x.array[:],   "rho (density)",
                       data_type="point", cmap="viridis")
    _plot_scalar_field(msh, drho_dphi.x.array[:], "drho/dphi (sensitivity)",
                       data_type="cell",  cmap="plasma")


# ---------------------------------------------------------------------------
# Test 2 – roundtrip: level-set → density → level-set
# ---------------------------------------------------------------------------

# def test_lsm_density_roundtrip():
#     """
#     phi → rho → phi'  should preserve the zero-isocontour topology.
#
#     We check only that sign(phi) is preserved at each node, i.e. material
#     nodes (phi < 0) remain material and void nodes (phi > 0) remain void
#     after the roundtrip.  A sign-flip rate <= 0.5% is accepted to allow for
#     a thin numerical transition layer near the interface.
#
#     Value accuracy is explicitly NOT checked: the rho_min floor collapses all
#     deep-void phi values to the same level, and normalize_levelset re-derives
#     a fresh SDF, so far-field magnitudes will differ by design.
#     """
#     mat, msh, V_phi, V2, phi0, bcs, ds_load = initialize_cantilever_problem()
#     vol_frac = 0.3
#     h_min    = min_mesh_size(msh)
#     phi0     = normalize_levelset(phi0, h_min)
#
#     # 1. phi → rho
#     V_rho = fem.functionspace(msh, ("DG", 0))
#     rho, _, meta = level_set_to_density(phi=phi0, V_rho=V_rho, vol_frac=vol_frac)
#
#
#     # 2. rho → phi'
#     phi_rt = density_to_level_set(rho=rho, V_phi=V_phi, vol_frac=vol_frac, meta=meta)
#
#     # 3. Normalize phi' to [-1, 1] for a consistent representation
#     phi_rt_norm = normalize_levelset(phi_rt, h_min)
#
#     # 4. Sign-flip rate (primary check) — exclude the near-zero transition band
#     phi0_vals  = phi0.x.array[:]
#     phi_rt_vals = phi_rt_norm.x.array[:]
#
#     near_zero  = np.abs(phi0_vals) < 0.05
#     phi0_far   = phi0_vals[~near_zero]
#     phi_rt_far = phi_rt_vals[~near_zero]
#
#     sign_flips = np.sum(np.sign(phi0_far) != np.sign(phi_rt_far))
#     flip_rate  = sign_flips / len(phi0_far)
#     print(f"Sign flips outside near-zero band: {sign_flips}/{len(phi0_far)}  ({flip_rate*100:.2f}%)")
#
#     # Informational: relative L2
#     diff_vals = phi0_vals - phi_rt_vals
#     rel_l2    = np.linalg.norm(diff_vals) / (np.linalg.norm(phi0_vals) + 1e-12)
#     print(f"Relative L2 error (FYI only):      {rel_l2:.4f}")
#
#     assert flip_rate <= 0.02, (
#         f"Too many sign flips in roundtrip: {sign_flips}/{len(phi0_far)} "
#         f"({flip_rate*100:.2f}% > 2%). "
#         "The phi<->rho conversion is corrupting the zero-isocontour."
#     )
#     print("test_lsm_density_roundtrip  PASSED")
#
#     # --- visual ---
#     diff_fn = fem.Function(V_phi)
#     diff_fn.x.array[:] = diff_vals
#
#     _plot_scalar_field(msh, phi0_vals,          "phi original",
#                        data_type="point", cmap="coolwarm")
#     _plot_scalar_field(msh, phi_rt_vals,        "phi roundtrip (normalised)",
#                        data_type="point", cmap="coolwarm")
#     _plot_scalar_field(msh, diff_fn.x.array[:], "phi diff",
#                        data_type="point", cmap="RdBu")
#

def test_density_to_level_set():
    """
    Test the density_to_level_set function with a simple case where the density
    is a known function of the level-set. This test checks if the inverse mapping
    correctly recovers the original level-set function from the density.
    """
    # Create a simple mesh and function space
    mat, msh, V_phi, V2, phi0, bcs, ds_load = initialize_cantilever_problem()
    vol_frac = 0.3
    h_min    = min_mesh_size(msh)
    phi0     = normalize_levelset(phi0, h_min)

    # Create a density function that is a known function of phi0
    V_rho = fem.functionspace(msh, ("DG", 0))
    rho, _, meta = level_set_to_density(phi=phi0, V_rho=V_rho, vol_frac=vol_frac)

    # Use the density_to_level_set function to recover phi
    t0 = time.time()
    phi_recovered = density_to_level_set(rho=rho, V_phi=V_phi, vol_frac=vol_frac)
    print(f"density_to_level_set  elapsed: {time.time() - t0:.3f} s")

    # Check if the recovered phi has the same sign as the original phi
    sign_match = np.sign(phi_recovered.x.array[:]) == np.sign(phi0.x.array[:])

    sign_match_perc = np.mean(sign_match) * 100
    print(f"Sign match percentage: {sign_match_perc:.2f}%")

    assert 1-sign_match_perc/100 < 0.02, "The recovered level-set does not preserve the sign of the original."

    print("test_density_to_level_set  PASSED")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_mapping_sign_preservation()
    test_lsm_to_density()
    test_lsm_density_roundtrip()