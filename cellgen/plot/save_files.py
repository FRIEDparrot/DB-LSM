from dolfinx.fem import Function
from pathlib import Path 
from dolfinx.io import XDMFFile, VTKFile

def save_function_to_file(phi: Function, path: Path | str = "topology_optimization_result.xdmf"):
    """
    Write the optimized level set function to an XDMF file for visualization.
    
    The resulting file can be opened in ParaView or other XDMF viewers.
    """
    mesh_obj = phi.function_space.mesh
    output_path = Path(path)
    if not output_path.is_absolute():
        output_path = output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == ".vtu":
        with VTKFile(mesh_obj.comm, str(output_path), "w") as vtk:
            vtk.write_function(phi)
        if mesh_obj.comm.rank == 0:
            print(f"Saved optimized level set to {output_path}")
        return
    elif output_path.suffix == ".xdmf":
        with XDMFFile(mesh_obj.comm, str(output_path), "w") as xdmf:
            xdmf.write_mesh(mesh_obj)
            xdmf.write_function(phi)
    else:
        raise ValueError("Unsupported file format. Please use .xdmf or .vtu extensions.")
    
    if mesh_obj.comm.rank == 0:
        print(f"Saved optimized level set to {output_path}")