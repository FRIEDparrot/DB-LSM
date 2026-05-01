from dolfinx import fem, io
import ufl
from typing_extensions import override

from cellgen.benchmarks.gripper_2d import initialize_gripper_2d
from cellgen.problems import SIMPOptimProblem
from cellgen.mechanics import strain, stress_e

from cellgen.problems.simp_problem import SIMPOptimProblemConfig
from cellgen.top import level_set_to_density
from cellgen.utils import element_centroids
from cellgen.utils.fast_linear_solver import solve_linear_problem


K_IN = 1.0e8
K_OUT = 1.0e8
F_IN = 1.5e7


class GripperSIMPProblem(SIMPOptimProblem):
    def __init__(self, config: SIMPOptimProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_Fin, ds_Fout, design_mask = initialize_gripper_2d(hole_x=0, hole_y=0)
        V0 = fem.functionspace(msh, ("DG", 0))
        super().__init__(
            mat, msh, V0=V0, config=config, design_mask=design_mask, 
        )
        # create the function space for displacement
        self.bcs = bcs
        self.V1 = V1
        self.V2 = V2
        self.ds_Fin = ds_Fin
        self.ds_Fout = ds_Fout

    @override
    def initialize_density(self) -> fem.Function:
        centroid = element_centroids(self.msh)
        rho = fem.Function(self.V0)
        rho.x.array[:] = 0.4

        # 1) void region (top-right)
        void = (centroid[:, 0] > 1.5) & (centroid[:, 1] > 0.8)
        rho.x.array[void] = 0.0

        # 2) solid column at (0.3, 0.5), d=0.15 -> r=0.075
        column = (centroid[:, 0] - 0.3) ** 2 + (centroid[:, 1] - 0.5) ** 2 < 0.075 ** 2
        rho.x.array[column] = 1.0

        # 3) solid panel under void: 0.75 < y < 0.8, x > 1.5
        panel = (centroid[:, 0] > 1.5) & (centroid[:, 1] > 0.75) & (centroid[:, 1] < 0.8)
        rho.x.array[panel] = 1.0
        return rho

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        k_in = fem.Constant(self.msh, K_IN)  # scale ~1e8
        k_out = fem.Constant(self.msh, K_OUT)  # same magnitude scale

        # --- Strain & stress ---
        epsilon_u = strain(u)
        epsilon_v = strain(v)
        sigma_u = stress_e(mu, lmbda, epsilon_u)

        # --- Material stiffness ---
        a_bulk = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        a_kin = ufl.inner(k_in * u[0], v[0]) * self.ds_Fin
        a_kout = ufl.inner(k_out * u[1], v[1]) * self.ds_Fout

        # =========================================================
        # 1. Neumann BC (Input force)
        # =========================================================
        traction_in = fem.Constant(self.msh, (F_IN, 0.0))  # scale ~1e7
        L_in = ufl.inner(traction_in, v) * self.ds_Fin

        # =========================================================
        # Final forms
        # =========================================================
        a = a_bulk + a_kin + a_kout
        L = L_in

        # --- Solve ---
        u_sol = fem.Function(self.V2)
        solve_linear_problem(a, L, u_sol, bcs=self.bcs)
        return u_sol
