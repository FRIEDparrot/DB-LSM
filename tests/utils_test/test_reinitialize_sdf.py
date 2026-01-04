import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
import ufl

from cellgen.utils.level_set_helper import reinitialize_level_set

def compute_grad_norm_L2(phi):
    V = phi.function_space
    msh = V.mesh
    grad_phi = ufl.grad(phi)
    grad_norm = ufl.sqrt(ufl.inner(grad_phi, grad_phi) + 1e-12)
    form = fem.form((grad_norm - 1.0) ** 2 * ufl.dx(msh))
    local_val = fem.assemble_scalar(form)
    global_val = msh.comm.allreduce(local_val, op=MPI.SUM)
    return np.sqrt(global_val)


def test_reinitialize_level_set():
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 40, 40)
    V = fem.functionspace(msh, ("CG", 1))
    
    x = ufl.SpatialCoordinate(msh)

    # Construct a level set following phi = -SDF convention:
    #   - phi > 0 inside (material)
    #   - phi < 0 outside (void)
    # This uses a smoothed circle but with non-unit gradient.
    R = 0.3
    # Level set (non-distance): -(r^2 - R^2)
    ls_expr = -((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2 - R**2)

    phi = fem.Function(V)
    phi.interpolate(fem.Expression(ls_expr, V.element.interpolation_points()))

    # This has |∇phi| ~ 2 r, not ≈1, so it is not a signed distance field
    err_before = compute_grad_norm_L2(phi)
    if MPI.COMM_WORLD.rank == 0:
        print(f"L2 error of |grad phi|-1 before reinit (level set): {err_before:e}")

    # Reinitialize
    phi_reinit = reinitialize_level_set(phi, nsteps=30, dtau=None)
    err_after = compute_grad_norm_L2(phi_reinit)
    if MPI.COMM_WORLD.rank == 0:
        print(f"L2 error of |grad phi|-1 after reinit (level set):  {err_after:e}")

    # Check that the sign is preserved: inside/outside classification
    phi_arr = phi_reinit.x.array
    # We just ensure that we have both positive and negative values (non-degenerate)
    if MPI.COMM_WORLD.rank == 0:
        print(
            f"Reinitialized phi range: [{phi_arr.min():.3e}, {phi_arr.max():.3e}]"
        )

    assert err_after < err_before, "Reinitialization did not reduce |∇phi|-1 error"
    assert err_after < 0.25, "Reinitialized |∇phi| not close enough to 1"
    assert phi_arr.min() < 0.0 and phi_arr.max() > 0.0, "Sign of level set got corrupted" 
    
if __name__ == "__main__":
    test_reinitialize_level_set()
