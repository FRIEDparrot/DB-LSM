from cellgen.utils.utils_functions import dirac_delta, heaviside
from firedrake import (
    IntervalMesh, FunctionSpace, Function, TrialFunction, dx, 
    TestFunction,assemble, SpatialCoordinate,
)

"""
Test dirac delta function implementation. 
"""

def test_dirac_delta():
    """
    Use assemble to calcualte the integral of the dirac delta function over a unit interval.
    """
    mesh = IntervalMesh(10000, -1.0, 1.0)
    x = SpatialCoordinate(mesh)[0]
    V = FunctionSpace(mesh, "CG", 2) 
    
    u = Function(V)
    u.interpolate(x)  # Center the delta at x=0.5 
    
    J = assemble(dirac_delta(u, a=0.1) * dx) 
    assert abs(J - 1.0) < 1e-6, f"Expected integral to be 1.0, but got {J}" 
    print("Dirac delta function test passed, result :", J)

if __name__ == "__main__":
    test_dirac_delta()