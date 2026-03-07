import dolfinx as dfx
import pyvista as pv
from dolfinx import fem, mesh, plot
import numpy as np

from cellgen.sdf import reinitialize_level_set
from cellgen.top.lsm_density import density_to_level_set, level_set_to_density
from cellgen.utils import min_mesh_size

from cellgen.problems import initialize_cantilever_problem

def _plot_field(msh, values, name: str, show_edges: bool = True, cmap: str = "viridis"):
    grid = pv.UnstructuredGrid(*plot.vtk_mesh(msh))
    grid.point_data[name] = values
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
    mat, msh, V0, phi0 = initialize_cantilever_problem()
    vol_frac = 0.3
    h_min = min_mesh_size(msh)
    rho = level_set_to_density(phi=phi0, vol_frac=vol_frac, h=h_min)

    # Plot input level-set
    _plot_field(msh, phi0.x.array[:], "phi0", show_edges=True, cmap="coolwarm")

    # Plot converted density
    _plot_field(msh, rho.x.array[:], "rho", show_edges=True, cmap="viridis")

    # Threshold plot for material/void view
    grid = pv.UnstructuredGrid(*plot.vtk_mesh(msh))
    grid.point_data["rho"] = rho.x.array[:]
    material = grid.threshold(value=vol_frac, scalars="rho")
    p_thr = pv.Plotter()
    p_thr.add_mesh(material, scalars="rho", cmap="viridis", show_edges=True)
    p_thr.add_text(f"rho >= {vol_frac:.2f}", font_size=10)
    p_thr.add_axes()
    p_thr.show()

    # Histogram for density distribution
    p_hist = pv.Chart2D()
    counts, edges = np.histogram(rho.x.array[:], bins=40, range=(0.0, 1.0))
    centers = 0.5 * (edges[:-1] + edges[1:])
    p_hist.line(centers, counts)
    p_hist.x_label = "rho"
    p_hist.y_label = "count"

    p_hist_view = pv.Plotter()
    p_hist_view.add_chart(p_hist)
    p_hist_view.show()

    # Quick numerical sanity checks
    rho_vals = rho.x.array[:]
    print(
        f"rho stats -> min: {rho_vals.min():.4f}, max: {rho_vals.max():.4f}, "
        f"mean: {rho_vals.mean():.4f}, target vol_frac: {vol_frac:.4f}"
    )

# show what phi0 is like
#     grid = pv.UnstructuredGrid(*plot.vtk_mesh(msh))
#     plotter = pv.Plotter()
#     grid.point_data["phi"] = phi0.x.array[:]
#     plotter.add_mesh(grid, show_edges=True)
#     plotter.show()

if __name__ == "__main__":
    test_lsm_to_density()