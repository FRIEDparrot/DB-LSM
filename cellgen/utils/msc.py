from dolfinx import fem, mesh, la
import ufl
import numpy as np
from dolfinx.fem import assemble_vector
from fontTools.misc import fixedTools
from petsc4py import PETSc
from mpi4py import MPI
import basix
from basix import CellType, make_quadrature
import warnings
from functools import lru_cache

from cellgen.utils.integrate_functions import heaviside

unit_scales = {
    'm': 1.0,
    'mm': 1e-3,
    'cm': 1e-2,
    'um': 1e-6,
    'μm': 1e-6,
    'nm': 1e-9,
}

def scale_mesh(msh:mesh.Mesh , factor: float=1.0):
    if factor == 1.0:
        return msh
    msh.geometry.x[:] *= factor
    return msh

def scale_mesh_to_unit(msh:mesh.Mesh, unit: str):
    if unit not in unit_scales:
        raise ValueError(f"Unknown unit '{unit}'. Supported units are: {list(unit_scales.keys())}")
    factor = unit_scales[unit]
    return scale_mesh(msh, factor)

def is_dg0_space(V: fem.FunctionSpace) -> bool:
    """Check if a function space is DG0 (Discontinuous Galerkin, order 0)."""
    b = V.element.basix_element
    return (
        b.family == basix.ElementFamily.P
        and b.degree == 0
        and b.discontinuous
    )

def is_cg1_space(V: fem.FunctionSpace) -> bool:
    """Check if a function space is CG1 (Continuous Galerkin, order 1)."""
    b = V.element.basix_element
    return (
        b.family == basix.ElementFamily.P
        and b.degree == 1
        and not b.discontinuous
    )

def _get_volume_vec(V: fem.FunctionSpace):
    # Create test function (constant = 1 on each element)
    v = ufl.TestFunction(V)
    L = v * ufl.dx
    volumes_vec = assemble_vector(fem.form(L))
    if hasattr(volumes_vec, "ghostUpdate"):
        volumes_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    return volumes_vec

@lru_cache(1)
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
    return _get_volume_vec(DG0).array.copy()

@lru_cache(1)
def nodal_volumes(msh) -> np.ndarray:
    """
    Compute the effective nodal volumes for each node in the mesh.
    This is used for volume constraints in level-set methods, where the volume contribution of each node is needed.

    Parameters:
    -----------
    mesh : dolfinx.mesh.Mesh
        The computational mesh

    Returns:
    --------
    nodal_volumes : np.ndarray
        Array of effective nodal volumes, indexed by node index
    """
    # Create CG1 space (continuous piecewise linear) - one DOF per node
    V1 = fem.functionspace(msh, ("CG", 1))
    nodal_volumes_vec = _get_volume_vec(V1)
    return nodal_volumes_vec.array.copy()

@lru_cache(1)
def element_centroids(msh) -> np.ndarray:
    """
    Compute the centroid of each element in the mesh.
    
    Parameters:
    -----------
    mesh : dolfinx.mesh.Mesh
        The computational mesh

    Returns:
    --------
    centroids : np.ndarray [num_cell, 3]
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

def volume_fraction_phi(msh: mesh.Mesh, phi: fem.Function, elem_mask: np.ndarray=None)\
        -> float:
    r"""
    Compute the volume fraction of the material defined by the level set function.
    This speed up 2x than integrating the Heaviside function over the domain.

    :param msh: Computational mesh.
    :param phi: Level set function.
    :param elem_mask: Boolean array indicating which nodes are in the design domain (True for free nodes, False for fixed nodes).
    .. math::

        V_f = \frac{\int_{\Omega} H(\Phi(x)) \, d\Omega }{\int_{\Omega} 1 \, d\Omega}
    
    :return: Volume fraction.
    """
    vols = element_volumes(msh)
    if elem_mask is None:
        elem_mask = np.ones_like(vols, dtype=bool)

    volume_all = np.sum(vols[elem_mask])
    V0 = fem.functionspace(msh, ("DG", 0))
    rho_dg0 = fem.Function(V0)
    rho_dg0.interpolate(
        fem.Expression(heaviside(phi), V0.element.interpolation_points)
    )
    assert len(rho_dg0.x.array) == len(vols), "Length of phi_dg0 does not match number of elements"
    
    # Project phi to DG0 space (one value per element) to match elem_volumes indexing
    volume_material = np.dot(vols[elem_mask], rho_dg0.x.array[elem_mask])  # only consider elements in the design domain
    
    return volume_material / volume_all 

@lru_cache(1)
def min_mesh_size(msh: mesh.Mesh) -> float:
    r"""
    Compute the minimum mesh size of the domain.
    
    :param msh: Mesh domain.
    
    ..math ::
        h_{min} = \min_{e \in \Omega} h_e   
    
    :return: Minimum mesh size.
    """
    V = fem.functionspace(msh, ("DG", 0))
    h = fem.Function(V)
    h.interpolate(fem.Expression(ufl.CellDiameter(msh), V.element.interpolation_points))
    local_min = np.min(h.x.array)
    h_min = msh.comm.allreduce(local_min, op=MPI.MIN)   # allow MPI version
    return h_min

def build_affine_mat(dx: float, dy: float, dz: float):
    affine_mat = np.array(
        [
            [1.0, 0, 0, dx],
            [0, 1.0, 0, dy],
            [0, 0, 1.0, dz],
            [0, 0, 0, 1.0],
        ],
        dtype=np.float64,
    )
    return affine_mat.reshape(-1)

def elem_gaussian_points(cell_type: CellType, degree: int):
    """Return the Gaussian quadrature points for a given cell type and degree."""
    # Get the quadrature points and weights
    points, weights = make_quadrature(cell_type, degree)
    return points

def evaluate_ufl_expression(expr, fallback_val=0.0):
    """
    Helper function to evaluate UFL expressions to float values.

    Args:
        expr: UFL expression to evaluate
        fallback_val: Default value if evaluation fails

    Returns:
        float: Evaluated value
    """
    try:
        return float(expr)
    except (TypeError, AttributeError):
        warnings.warn(f"Could not evaluate UFL expression to float. Returning fallback value {fallback_val}.")
        return fallback_val

def node_mask_from_elem_mask(
    V1: fem.FunctionSpace,
    elem_mask: np.ndarray,
    strict: bool = False,
) -> np.ndarray:
    """
    Get node/dof mask from element mask.

    strict=True:
        Start with all dofs free, then fix dofs belonging to solid elements.
        Boundary dofs shared by free and solid cells become fixed.

    strict=False:
        Start with all dofs fixed, then free dofs belonging to free elements.
        Boundary dofs shared by free and solid cells become free.
    """
    local_elem_cnt = V1.mesh.topology.index_map(V1.mesh.topology.dim).size_local
    assert len(elem_mask) == local_elem_cnt, (
        f"elem_mask length {len(elem_mask)} does not match local cell count {local_elem_cnt}"
    )

    dofmap = V1.dofmap
    dofs_number = dofmap.index_map.size_local + dofmap.index_map.num_ghosts
    if strict:
        node_mask = np.ones(dofs_number, dtype=bool)
        fixed_cells = np.flatnonzero(elem_mask == 0)
        if len(fixed_cells) > 0:
            fixed_dofs = np.unique(
                np.concatenate([dofmap.cell_dofs(int(cell)) for cell in fixed_cells])
            )
            node_mask[fixed_dofs] = False
    else:
        node_mask = np.zeros(dofs_number, dtype=bool)

        free_cells = np.flatnonzero(elem_mask == 1)
        if len(free_cells) > 0:
            free_dofs = np.unique(
                np.concatenate([dofmap.cell_dofs(int(cell)) for cell in free_cells])
            )
            node_mask[free_dofs] = True

    return node_mask
