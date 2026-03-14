import time

import dolfinx as dfx
import pyvista as pv
from dolfinx import fem, mesh, plot
import numpy as np

from cellgen.sdf import reinitialize_level_set
from cellgen.top.density_levelset import normalize_levelset
from cellgen.top.lsm_density import density_to_level_set, level_set_to_density
from cellgen.utils import min_mesh_size

from cellgen.problems import initialize_cantilever_problem

def _plot_field(msh, values, name: str, show_edges: bool = True, cmap: str = "viridis", plot_type="point"):
    grid = pv.UnstructuredGrid(*plot.vtk_mesh(msh))
    if plot_type=="point" :
        grid.point_data[name] = values
    else:
        grid.cell_data[name] = values
    p = pv.Plotter()
    p.add_mesh(
        grid,
        scalars=name,
        show_edges=show_edges,
        cmap=cmap,
        scalar_bar_args={"title": name},
    )
    p.add_axes()
    p.show()


def test_lsm_to_density():
    mat, msh, V_phi, V2, phi0, bcs, ds_load = initialize_cantilever_problem()
    vol_frac = 0.3
    h_min = min_mesh_size(msh)
    phi0 = normalize_levelset(phi0, h_min)

    t = time.time()
    V_rho = fem.functionspace(msh, ("DG", 0))
    rho = level_set_to_density(phi=phi0, V_rho=V_rho ,vol_frac=vol_frac)
    delta_t = time.time() - t
    print("time cost :", delta_t)
    
    # Plot input level-set
    _plot_field(msh, phi0.x.array[:], "input_levelset", show_edges=True, cmap="coolwarm")

    # Plot converted density
    _plot_field(msh, rho.x.array[:], "rho", show_edges=True, cmap="viridis", plot_type="element")
    
    # # Threshold plot for material/void view
    # grid = pv.UnstructuredGrid(*plot.vtk_mesh(msh))
    # grid.point_data["rho"] = rho.x.array[:]
    # material = grid.threshold(value=vol_frac, scalars="rho")
    # p_thr = pv.Plotter()
    # p_thr.add_mesh(material, scalars="rho", cmap="viridis", show_edges=True)
    # p_thr.add_text(f"rho >= {vol_frac:.2f}", font_size=10)
    # p_thr.add_axes()
    # p_thr.show()

    # # Histogram for density distribution
    # p_hist = pv.Chart2D()
    # counts, edges = np.histogram(rho.x.array[:], bins=40, range=(0.0, 1.0))
    # centers = 0.5 * (edges[:-1] + edges[1:])
    # p_hist.line(centers, counts)
    # p_hist.x_label = "rho"
    # p_hist.y_label = "count"

    # p_hist_view = pv.Plotter()
    # p_hist_view.add_chart(p_hist)
    # p_hist_view.show()

    # # Quick numerical sanity checks
    # rho_vals = rho.x.array[:]
    # print(
    #     f"rho stats -> min: {rho_vals.min():.4f}, max: {rho_vals.max():.4f}, "
    #     f"mean: {rho_vals.mean():.4f}, target vol_frac: {vol_frac:.4f}"
    # )

# def test_density_to_lsm():
#     # Create a synthetic density field on the cantilever mesh
#     mat, msh, V_phi, V2, phi0, bcs, ds_load = initialize_cantilever_problem()
#     vol_frac = 0.35
#     offset = 0.01
#
#     V0 = fem.functionspace(msh, ("DG", 0))
#     rho = fem.Function(V0)
#     dof_coords = V0.tabulate_dof_coordinates()
#     x_max = np.max(dof_coords[:, 0])
#     y_max = np.max(dof_coords[:, 1])
#     rho_vals = 0.5 + 0.25 * np.sin(2 * np.pi * dof_coords[:, 0] / x_max) * np.cos(
#         2 * np.pi * dof_coords[:, 1] / y_max
#     )
#     rho.x.array[:] = np.clip(rho_vals, 0.0, 1.0)
#     rho.x.scatter_forward()
#
#     _plot_field(msh, rho.x.array[:], "input_density", show_edges=True, cmap="viridis")
#
#     # Convert density to level-set and verify basic consistency
#     level_set = density_to_level_set(rho=rho, V_phi=V0, vol_frac=vol_frac, offset=offset)
#
#     assert isinstance(level_set, fem.Function)
#     assert level_set.function_space == rho.function_space
#
#     expected_mask = (rho.x.array + offset - vol_frac) >= 0.0
#     actual_mask = level_set.x.array >= 0.0
#     agreement = np.mean(expected_mask == actual_mask)
#
#     assert agreement > 0.95
#     assert np.any(level_set.x.array > 0.0) and np.any(level_set.x.array < 0.0)
#
#     _plot_field(msh, level_set.x.array[:], "converted_level_set", show_edges=True, cmap="coolwarm")
#
# if __name__ == "__main__":
#     test_lsm_to_density()
    # test_density_to_lsm()
