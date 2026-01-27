from typing import Any
from dolfinx import fem 
from dolfinx.fem import Function, FunctionSpace
from pathlib import Path 
from dolfinx.io import XDMFFile, VTKFile

"""
Quick functions used for test and plotting/saving files.
"""

def save_expr_to_file(V:FunctionSpace, expr: Any, path: str="expression_output.xdmf", name=None):
    """
    Save a given expression to an XDMF or VTK file for visualization.
    
    Parameters:
    - expr: The expression or function to be saved.
    """
    f_func = Function(V)
    f_func.interpolate(fem.Expression(expr, V.element.interpolation_points()))
    save_function_to_file(f_func, path, name)

def save_function_to_file(phi: Function, path: Path | str = "topology_optimization_result.xdmf", name=None):
    """
    Write the optimized level set function to an XDMF file for visualization.
    
    The resulting file can be opened in ParaView or other XDMF viewers.
    """
    preNmae = None
    if name is not None:
        preNmae = phi.name
        phi.name = name 
        
    mesh_obj = phi.function_space.mesh
    output_path = Path(path)
    if not output_path.is_absolute():
        output_path = output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == ".vtu":
        with VTKFile(mesh_obj.comm, str(output_path), "w") as vtk:
            vtk.write_function(phi)
    elif output_path.suffix == ".xdmf":
        with XDMFFile(mesh_obj.comm, str(output_path), "w") as xdmf:
            xdmf.write_mesh(mesh_obj)
            xdmf.write_function(phi)
    else:
        raise ValueError("Unsupported file format. Please use .xdmf or .vtu extensions.")
    
    if preNmae is not None:
        phi.name = preNmae # restore original name 
    
    if mesh_obj.comm.rank == 0:
        print(f"Saved optimized level set to {output_path}")