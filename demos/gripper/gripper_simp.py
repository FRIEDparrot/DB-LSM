from dolfinx import fem
import ufl
from cellgen.benchmarks.gripper_2d import initialize_gripper_2d
from cellgen.problems import SIMPOptimProblem
from cellgen.mechanics import strain, stress_e

from cellgen.problems.simp_problem import SIMPOptimProblemConfig
from cellgen.utils.fast_linear_solver import solve_linear_problem


class GripperSIMPProblem(SIMPOptimProblem):
    def __init__(self, config: SIMPOptimProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_Fin, ds_Fout, design_mask = initialize_gripper_2d()
        V0 = fem.functionspace(msh, ("DG", 0))
        super().__init__(
            mat, msh, V0=V0, config=config
        )
        # create the function space for displacement
        self.bcs = bcs
        self.V = V2
        self.ds_Fin = ds_Fin
        self.ds_Fout = ds_Fout

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        u = ufl.TrialFunction(self.V)
        v = ufl.TestFunction(self.V)

        # --- Strain & stress ---
        epsilon_u = strain(u)
        epsilon_v = strain(v)
        sigma_u = stress_e(mu, lmbda, epsilon_u)

        # --- Material stiffness ---
        a_bulk = ufl.inner(sigma_u, epsilon_v) * ufl.dx

        # =========================================================
        # 1. Neumann BC (Input force)
        # =========================================================
        traction_in = fem.Constant(self.msh, (0.0, -1.5e6))  # scale ~1e6
        L_in = ufl.inner(traction_in, v) * self.ds_Fin

        # =========================================================
        # 2. Robin BC (Output spring)
        # sigma·n + k_out u = 0  → contributes to bilinear form
        # =========================================================
        k_out = fem.Constant(self.msh, 2.0e6)  # same magnitude scale

        a_robin = k_out * ufl.inner(u, v) * self.ds_Fout

        # =========================================================
        # Final forms
        # =========================================================
        a = a_bulk + a_robin
        L = L_in

        # --- Solve ---
        u_sol = fem.Function(self.V)
        solve_linear_problem(a, L, u_sol, bcs=self.bcs)

        return u_sol

