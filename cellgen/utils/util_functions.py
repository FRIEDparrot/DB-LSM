from dolfinx import fem, mesh, la
import ufl
import numpy as np
from dolfinx.fem import assemble_vector 
from cellgen.utils.integrate_functions import heaviside
from petsc4py import PETSc
from mpi4py import MPI


def element_volumes(msh) -> np.ndarray:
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
    DG0 = fem.functionspace(msh, ("DG", 0))
    
    # Create test function (constant = 1 on each element)
    v = ufl.TestFunction(DG0)
    L = v * ufl.dx
    volumes_vec = assemble_vector(fem.form(L))
    if hasattr(volumes_vec, "ghostUpdate"):
        volumes_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    
    return volumes_vec.array

def element_centroids(msh) -> np.ndarray:
    """
    Compute the centroid of each element in the mesh.
    
    Parameters:
    -----------
    mesh : dolfinx.mesh.Mesh
        The computational mesh
        
    Returns:
    --------
    centroids : np.ndarray
        Array of element centroids, indexed by cell index
    """
    num_cells = msh.topology.index_map(msh.topology.dim).size_local
    centroids = np.zeros((num_cells, 3))   # always 3D coordinates for centroids
    
    try:
        connectivity = msh.topology.connectivity(msh.topology.dim, 0)
    except RuntimeError:
        # Create connectivity if it does not exist 
        msh.topology.create_connectivity(msh.topology.dim, 0)
        connectivity = msh.topology.connectivity(msh.topology.dim, 0)
    
    x = msh.geometry.x
    for cell in range(num_cells):
        cell_entities = connectivity.links(cell)
        vertices = x[cell_entities]
        centroids[cell, :] = np.mean(vertices, axis=0)
    return centroids
    
def volume_fraction(domain: mesh.Mesh, phi: fem.Function) -> float:
    r"""
    Compute the volume fraction of the material defined by the level set function.
    This speed up 2x than integrating the Heaviside function over the domain.
    
    :param iso: Level set function.
    ..math ::
        V_f = \frac{\int_{\Omega} H(\Phi(x)) d\Omega   
    
    :return: Volume fraction.
    """
    elem_volumes = element_volumes(domain)
    volume_all = np.sum(elem_volumes)
    
    # Project phi to DG0 space (one value per element) to match elem_volumes indexing
    DG0 = fem.functionspace(domain, ("DG", 0))
    phi_dg0 = fem.Function(DG0)
    phi_dg0.interpolate(phi)
    
    phi_array = phi_dg0.x.array
    volume_material = (elem_volumes[phi_array >= 0]).sum()
    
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
    h.interpolate(fem.Expression(ufl.CellDiameter(domain), V.element.interpolation_points()))
    local_min = np.min(h.x.array)
    # h_min = domain.comm.allreduce(local_min, op=MPI.MIN)   # allow MPI version
    return local_min
