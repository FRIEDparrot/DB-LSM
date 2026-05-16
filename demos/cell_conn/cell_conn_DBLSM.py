from dolfinx import fem
from dolfinx_mpc import LinearProblem as MPCLinearProblem
import ufl

from cellgen.utils import Region
from cellgen.cells import StrutCell
from cellgen.mechanics import strain, stress_e
from cellgen.problems import DensityLSMOptimProblem, DensityLSMProblemConfig
from cellgen.benchmarks import initialize_cell_conn_2d, initialize_cell_conn_3d

"""
reused for the 2D and 3D lattice dataset generation 
"""

class CellConnDBLSMProblem(DensityLSMOptimProblem):
    def __init__(self,
                 config: DensityLSMProblemConfig,
                 cell_left:StrutCell,
                 cell_right:StrutCell,
                 set_to_mid_vf=False,
                 dim: int = 2,
                 **kwargs):
        # Cell definition remains canonical; placement is through target regions.
        assert dim == cell_left.dim == cell_right.dim, "Dimension mismatch between input cells and specified dimension."
        if dim == 2:
            mat, msh, V0, V1, V2, phi0, rho0, bcs, ds_load, design_mask, mpc, vf = initialize_cell_conn_2d(
                cell1=cell_left,
                cell2=cell_right,
                **kwargs,
            )
        elif dim == 3:
            mat, msh, V0, V1, V2, phi0, rho0, bcs, ds_load, design_mask, mpc, vf = initialize_cell_conn_3d(
                cell1=cell_left,
                cell2=cell_right,
                **kwargs,
            )
        else:
            raise ValueError("Unsupported dimension: {}".format(dim))
        if set_to_mid_vf:
            # Override volume fraction to be the average of the two cells' volume fractions.
            config.vol_frac = vf
            print("Setting initial volume fraction to {:.3f} based on cell geometries.".format(vf))
        config.strict_boundary_mask=True # enforce strict boundary mask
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

        # ======  initialize_solver(self) ====================
        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)

        self._mu = fem.Function(self.V0)
        self._lmbda = fem.Function(self.V0)

        eps_u = strain(u)
        sigma_u = stress_e(mu=self._mu, lmbda=self._lmbda, epsilon=eps_u)
        eps_v = strain(v)

        self._a = ufl.inner(sigma_u, eps_v) * ufl.dx

        # Horizontal traction on left boundary (x = -1.55).
        traction = fem.Constant(self.msh, (1e5, 0.0)) if dim == 2 else fem.Constant(self.msh, (1e5, 0.0, 0.0))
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
            petsc_options={
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",  # use mumps solver for 3D problem
                "mat_mumps_icntl_14": 80,  # memory relaxation %
                "mat_mumps_icntl_24": 1,  # null pivot detection
            },
        )
        self._u_sol = mpc_problem.solve()
        return self._u_sol
