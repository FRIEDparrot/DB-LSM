from dolfinx import fem
from dolfinx_mpc import LinearProblem as MPCLinearProblem
import ufl

from cellgen.utils import Region
from cellgen.cells import StrutCell
from cellgen.cells.data import get_diamond_data_2d, get_rect_pivot_data_2d
from cellgen.mechanics import strain, stress_e
from cellgen.problems import DensityLSMOptimProblem, DensityLSMProblemConfig
from cellgen.benchmarks.cell_conn import initialize_cell_conn_top



class CellConnDBLSMProblem(DensityLSMOptimProblem):
    def __init__(self, config: DensityLSMProblemConfig, cell_left=None, cell_right=None, mid_volume_frac=True):
        # Cell definition remains canonical; placement is through target regions.
        cell_region = Region([0.0, 0.0], [1.0, 1.0], dim=2)
        points_left, grid_left = get_rect_pivot_data_2d(t=0.25)
        points_right, grid_right = get_diamond_data_2d(t=0.1)
        pivot_cell = StrutCell(region=cell_region, points=points_left, grid=grid_left)
        diamond_cell = StrutCell(region=cell_region, points=points_right, grid=grid_right)
        if cell_left is None:
            cell_left = pivot_cell
        if cell_right is None:
            cell_right = diamond_cell

        mat, msh, V0, V1, V2, phi0, rho0, bcs, ds_load, design_mask, mpc, periodic_master, vf = initialize_cell_conn_top(
            cell1=cell_left,
            cell2=cell_right,
            center_holes=(3, 3),
            center_hole_radius=0.03,
            center_void_factors=6.0,
        )
        if mid_volume_frac:
            # Override volume fraction to be the average of the two cells' volume fractions.
            config.vol_frac = vf
            print("Setting initial volume fraction to {:.3f} based on cell geometries.".format(vf))
        elif abs(vf - config.vol_frac) > 0.05:
            print("Warning: Initial volume fraction ({:.3f}) differs significantly from reference ({:.3f}). "
                  "Consider adjusting the volume fraction or set mid_volume_frac=True".format(vf, config.vol_frac))

        super().__init__(
            mat=mat,
            msh=msh,
            V0=V0,
            V1=V1,
            phi0=phi0,
            config=config,
            design_mask=design_mask,
        )

        self.V2 = V2
        self.rho0 = rho0
        self.bcs = bcs
        self.ds_load = ds_load
        self.mpc = mpc
        self.periodic_master = periodic_master

        self.initialize_solver()

    def initialize_solver(self):
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)

        self._mu = fem.Function(self.V0)
        self._lmbda = fem.Function(self.V0)

        eps_u = strain(u)
        sigma_u = stress_e(mu=self._mu, lmbda=self._lmbda, epsilon=eps_u)
        eps_v = strain(v)

        self._a = ufl.inner(sigma_u, eps_v) * ufl.dx

        # Horizontal traction on left boundary (x = -1.55).
        traction = fem.Constant(self.msh, (1e5, 0.0))
        self._L = ufl.inner(traction, v) * self.ds_load
        self._u_sol = fem.Function(self.V2)

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]

        mpc_problem = MPCLinearProblem(
            self._a,
            self._L,
            self.mpc,
            bcs=self.bcs,
            petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        )
        self._u_sol = mpc_problem.solve()
        return self._u_sol
