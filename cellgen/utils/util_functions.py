from dolfinx import fem, mesh
import ufl
import numpy as np
from dolfinx.fem import assemble_vector 
from cellgen.utils.integrate_functions import heaviside
from petsc4py import PETSc

def element_volumes(mesh) -> np.ndarray:
    """
    Compute the volume of each element in the mesh.
    
    Parameters:
    -----------
    mesh : dolfinx.mesh.Mesh
        The computational mesh
        
    Returns:
    --------
    volumes : np.ndarray
        Array of element volumes, indexed by cell index
    """
    # Create DG0 (piecewise constant) space - one DOF per element
    # For DG0 elements, each test function v is constant (value = 1) over its cell and 0 elsewhere
    DG0 = fem.functionspace(mesh, ("DG", 0))
    
    # Create test function (constant = 1 on each element)
    v = ufl.TestFunction(DG0)
    L = v * ufl.dx
    volumes_vec = assemble_vector(fem.form(L))
    if hasattr(volumes_vec, "ghostUpdate"):
        volumes_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    
    return volumes_vec.array

def volume_fraction(domain: mesh.Mesh, phi: fem.Function) -> float:
    r"""
    Compute the volume fraction of the material defined by the level set function.
    
    :param iso: Level set function.
    
    ..math ::
        V_f = \frac{\int_{\Omega} H(\Phi(x)) d\Omega   
    
    :return: Volume fraction.
    """
    volume_material = fem.assemble_scalar(fem.form(heaviside(phi) * ufl.dx))
    volume_all = fem.assemble_scalar(fem.form(1.0 * ufl.dx(domain)))
    return volume_material / volume_all


def min_mesh_size(domain: mesh.Mesh) -> float:
    r"""
    Compute the minimum mesh size of the domain.
    
    :param domain: Mesh domain.
    
    ..math ::
        h_{min} = \min_{e \in \Omega} h_e   
    
    :return: Minimum mesh size.
    """
    V = fem.functionspace(domain, ("DG", 0))
    h = fem.Function(V)
    h.interpolate(fem.Expression(
        ufl.CellDiameter(domain), V.element.interpolation_points())
    )
    h_min = np.min(h.x.array)
    return h_min
