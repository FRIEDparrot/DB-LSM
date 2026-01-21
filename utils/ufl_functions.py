from dolfinx import fem, mesh
from cellgen.utils.integrate_functions import heaviside
import ufl
import numpy as np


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