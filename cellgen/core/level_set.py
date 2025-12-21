from firedrake import (
    TrialFunction, FunctionSpace, Function, TestFunction, FacetNormal,
    ds, assemble, solve, Mesh,
    grad, div, dx, inner, sqrt, conditional, lt, gt, Constant,
)
from firedrake.adjoint import ReducedFunctional

"""
Level set Topology optimization solver 
"""

def _iso_from_sdf(sdf, iso_value=0.0):
    """
    Create an isosurface level set from a signed distance function.

    :param sdf: Signed distance function.
    :param iso_value: Isovalue for the level set.
    :return: Level set function.
    """
    return -sdf + iso_value



def _spread_velocity(iso: Function, 
                     speed_vector:Function, dt=0.1, num_iter=30):
    """
    Spread the velocity field defined on the level set to the entire domain.

    .. math::
        \frac{\partial \Phi(x, t)}{\partial t} + \nabla \Phi(x, t) \cdot \frac{dx}{dt} = 0
    
    :param iso: Level set function.
    :param speed_vector: Velocity field defined on the level set.
    :param dt: Time step for spreading.
    :param num_iter: Number of iterations for spreading.
    :return: Spread velocity field.
    """
    
    V = speed_vector.function_space()
    phi0 = Function(V) 
    phi = Function(V)
    v = TestFunction(V) 
    t = Constant(0.0)
    
    # assign iso to phi 
    phi0.assign(iso) 
    
    a = inner((phi - phi0) / dt, v) * dx + (grad(phi) * speed_vector * grad(v)) * dx 
    L = 0 * v * dx
    for _ in range(num_iter):
        t.assign(t + dt)
        solve(a == L, phi)
        phi0.assign(phi)

    return phi


def _compute_sensitivity(iso: Function, 
                         u: Function,
                         w: Function):
    """
    Compute the sensitivity of the objective function with respect to the level set.

    :param iso: Level set function.
    :param objective: Reduced functional representing the objective.
    :param volume_constraint: Reduced functional representing the volume constraint (optional).
    :return: Sensitivity function.
    """
    V = iso.function_space()
    sensitivity = Function(V)
    
    # Compute objective sensitivity
    dJdphi = objective.derivative(iso)
    sensitivity.assign(dJdphi)
    
    # If volume constraint is provided, compute its sensitivity and add
    if volume_constraint is not None:
        dVdphi = volume_constraint.derivative(iso)
        sensitivity += dVdphi
    
    return sensitivity 
