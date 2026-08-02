import pyvista as pv
from dolfinx import fem, plot
from cellgen.utils import is_dg0_space, is_cg1_space

def plot_function_pv(func:fem.Function, title="Function Visualization", show_edges=True):
    """
    Visualize a FEniCSx function using PyVista.

    Parameters:
    - func: A FEniCSx Function to visualize.
    - title: Title for the plot.
    - show_edges: Whether to show mesh edges in the visualization.
    """
    # Extract the mesh and function values
    V = func.function_space
    msh = V.mesh
    values = func.x.array

    grid = pv.UnstructuredGrid(*plot.vtk_mesh(msh))
    # Add the function values as point data to the PyVista mesh
    if is_dg0_space(V):
        grid.cell_data["func"] = values
    elif is_cg1_space(V):
        grid.point_data["Function Values"] = values
    else:
        raise ValueError("Function space must be either DG0 or CG1 for visualization.")

    # Create a PyVista plotter and add the mesh with the function values
    plotter = pv.Plotter()
    plotter.add_mesh(grid, show_edges=show_edges)
    plotter.add_title(title)
    plotter.show_axes()

    # Display the plot
    plotter.show()