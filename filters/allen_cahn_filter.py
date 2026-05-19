from dolfinx import fem
import ufl
import numpy as np
from dolfinx.fem.petsc import NonlinearProblem


def f_potential(u):
    return u ** 3 - u

class AllenCahnFilter:
    r"""
    Allen-Cahn Phase-Field Filter for Level Set Regularization.

    Post-Smooth Filter, apply on the level-set field after each update to smooth the boundary and remove small islands.

    This filter solves the time-dependent Allen-Cahn equation for a few pseudo-time steps.
    It introduces surface tension forces that effectively remove small floating islands
    (high curvature regions) and smooth the boundary.
    
    Equation:
        .. math::
            \frac{ \partial \phi }{ \partial t } = \varepsilon^{2} \nabla^{2} \phi  - f (\phi )
    
    Where f(\phi) is the derivative of the double-well potential
        .. math::
            W(\phi) = (1 - \phi^2)^2 / 4.

    which yields:
        .. math::
             f(\phi) = \phi^3 - \phi.

    for above equation, see https://www.sciencedirect.com/science/article/pii/S0021999125001147 
    
    for Allen-Chan's article which first proposed this, see https://www.sciencedirect.com/science/article/pii/0001616079901962

    This filter expects the input to be loosely in the range [-1, 1].
    If used on an SDF (Signed Distance Function), the filter internally projects
    the input to [-1, 1] to ensure the cubic reaction term doesn't explode.
    """
    def __init__(self,
                V: fem.FunctionSpace,
                h_min: float,
                epsilon_scale: float = 2.0,
                mobility: float = 5.0,
                dt: float = 0.1,
                steps: int = 1):
        """
        Args:
            V: Function space (scalar).
            h_min: Minimum mesh size.
            epsilon_scale: Controls the interface width. Epsilon = scale * h_min.
                Larger values = smoother, thicker interface (more island removal).
            mobility: Coefficient M in the equation. Controls speed of evolution.
            dt: Pseudo-time step size.
            steps: Number of AC steps to apply per filter call.
        """
        self.V = V
        self.dt = dt
        self.dt_c = fem.Constant(V.mesh, self.dt)
        self.steps = steps
        self.epsilon_scale = epsilon_scale
        self.h_min = h_min
        self.epsilon = self.epsilon_scale * self.h_min
        self.eps_c = fem.Constant(V.mesh, self.epsilon)
        self.mobility = fem.Constant(V.mesh, mobility)

        self.phi = fem.Function(self.V)  # input
        self.phi_old = fem.Function(self.V)  # store the result

        psi = ufl.TestFunction(self.V)

        # since it's a time-dependent problem
        F = ufl.inner(self.phi - self.phi_old, psi) * ufl.dx + \
            self.mobility * self.dt_c * (
                self.eps_c **2 * ufl.inner(ufl.grad(self.phi), ufl.grad(psi))
                + f_potential(self.phi) * psi
            ) * ufl.dx
        
        # The prefix allows you to set solver options specifically for this problem:
        petsc_options = {
            # Nonlinear solvers (SNES)
            "snes_type": "newtonls",          # Newton line-search
            "snes_linesearch_type": "bt",     # backtracking line search
            "snes_atol": 1e-8,
            "snes_rtol": 1e-6,

            # Linear Solver (KSP)
            "ksp_error_if_not_converged": True,
            "ksp_type": "cg",
            "ksp_rtol": 1e-8,

            # Preconditioner (PC)
            "pc_type": "hypre",
            "pc_hypre_type": "boomeramg",
            "pc_hypre_boomeramg_max_iter": 1,
            "pc_hypre_boomeramg_cycle_type": "v",
        }
        self.problem = NonlinearProblem(
            F, self.phi, petsc_options_prefix="allen_cahn_", petsc_options=petsc_options,
        )

    def apply(self, phi: fem.Function, nodal_mask:np.ndarray|None=None) -> fem.Function:
        """
        Solve the Allen-Cahn equation to smooth the input level-set function.

        The phi should be loosely in the range [-1, 1].
        The filter will internally clip it to ensure stability.
        :param phi:
        :param nodal_mask: nodal mask of the function phi
        :return:
        """
        # Create a copy of phi to evolve
        if nodal_mask is None:
            nodal_mask = np.ones_like(phi.x.array, dtype=bool)

        # assign the value of phi to self.phi and self.phi_old
        self.phi.x.array[:] = np.clip(phi.x.array, -1.0, 1.0)
        self.phi_old.x.array[:] = self.phi.x.array

        # Time-stepping loop
        for _ in range(self.steps):
            self.phi_old.x.array[nodal_mask] = self.phi.x.array[nodal_mask]
            # phi_sol = self.problem.solve()
            self.problem.solve()
            converged = self.problem.solver.getConvergedReason()
            num_iter = self.problem.solver.getIterationNumber()
            assert converged > 0, f"Allen-Cahn solver did not converge. Reason: {converged}, Iterations: {num_iter}"
            self.phi.x.array[~nodal_mask] = phi.x.array[~nodal_mask]  # keep unchanged for masked nodes

        # Update phi_new for the next iteration
        phi_filtered =  fem.Function(self.V)
        phi_filtered.x.array[:] = self.phi.x.array
        phi_filtered.x.scatter_forward()  # ensure consistency across processes
        return phi_filtered
