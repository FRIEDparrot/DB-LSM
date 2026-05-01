from dolfinx import fem, io
import ufl
from typing_extensions import override

from cellgen.benchmarks.gripper_2d import initialize_gripper_2d
from cellgen.problems import SIMPOptimProblem
from cellgen.mechanics import strain, stress_e

from cellgen.problems.simp_problem import SIMPOptimProblemConfig
from cellgen.utils import element_centroids
from cellgen.utils.fast_linear_solver import LinearSolver


K_IN = 1.0e8
K_OUT = 1.0e8
F_IN = 1.0e7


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
        self.initialize_solver()


    @override
    def initialize_density(self) -> fem.Function:
        centroid = element_centroids(self.msh)
        rho = fem.Function(self.V0)
        rho.x.array[:] = 0.4
        rho.x.array[~self.design_mask] = 1.0

        # 3) solid panel under void: 0.75 < y < 0.8, x > 1.5
        void = (centroid[:, 0] >= 1.5) & (centroid[:, 1] >= 0.8)
        rho.x.array[void] = 0.0
        return rho

    def initialize_solver(self):
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        k_in = fem.Constant(self.msh, K_IN)  # scale ~1e8
        k_out = fem.Constant(self.msh, K_OUT)  # same magnitude scale

        self._mu = fem.Function(self.V0)
        self._lmbda = fem.Function(self.V0)
        # --- Strain & stress ---
        epsilon_u = strain(u)
        epsilon_v = strain(v)
        sigma_u = stress_e(self._mu, self._lmbda,epsilon=epsilon_u)

        # prescribed displacement for traction boundary condition
        u1 = fem.Constant(self.msh, 0.05)
        # --- Material stiffness ---
        a_bulk = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        a_kin = ufl.inner(k_in * u[0], v[0]) * self.ds_Fin
        a_kout = ufl.inner(k_out * u[1], v[1]) * self.ds_Fout
        # traction applied
        traction_in = fem.Constant(self.msh, (F_IN, 0.0))  # scale ~1e7
        L_in = ufl.inner(traction_in, v) * self.ds_Fin
        L_out = ufl.inner(k_out * u1, v[1]) * self.ds_Fout

        self._u_sol = fem.Function(self.V2)
        # =========================================================
        # Final forms
        # =========================================================
        a = a_bulk + a_kin + a_kout
        L = L_in + L_out
        self._solver = LinearSolver(comm=self.msh.comm, a=a, bcs=self.bcs)
        self._L_form = fem.form(L)

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        # --- Solve ---
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._solver.solve(u=self._u_sol, L_form=self._L_form)
        return self._u_sol
