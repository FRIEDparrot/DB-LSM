from dolfinx import fem
import ufl
from dolfinx_mpc import LinearProblem as MPCLinearProblem

from cellgen.cells import StrutCell
from cellgen.benchmarks import initialize_cell_conn_2d
from cellgen.materials import StructuralSteel
from cellgen.mechanics import strain, effective_stress_u
from cellgen.problems import LevelSetOptimProblem, LevelSetProblemConfig
from cellgen.utils import heaviside, Region

"""
This file use a 2D cell with transition connection region 
It firstly uses gmsh to create cell and initialize connection region. 
"""

class CellConnLSMProblem(LevelSetOptimProblem):
    def __init__(self, 
                 cell1:StrutCell, cell2:StrutCell, 
                 config: LevelSetProblemConfig, 
                 dim: int=2):
        # Define level set configuration
        mat, msh, V0, V1, V2, phi0, rho0, bcs, ds_load, design_mask, mpc, vf = initialize_cell_conn_2d(cell1=cell1, cell2=cell2)

        super().__init__(StructuralSteel, msh, V1=V1, phi0=phi0, config=config, design_mask=design_mask)
        self.V2 = V2
        self.ds_load = ds_load
        self.traction = fem.Constant(msh, (1e5, 0.0)) if dim == 2 else fem.Constant(self.msh, (1e5, 0.0, 0.0))
        self.mpc = mpc
        self.bcs = bcs
        
    def compute_displacement(
        self,
        phi: fem.Function,
    ) -> fem.Function:
        u, v = ufl.TrialFunction(self.V2), ufl.TestFunction(self.V2)
        rho = heaviside(phi)
        sigma_u = effective_stress_u(self.mat.mu, self.mat.lmbda, rho=rho, u=u)
        eps_v = strain(v)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(self.traction, v) * self.ds_load
        problem = MPCLinearProblem(a, L, self.mpc, bcs=self.bcs, petsc_options={
            "ksp_type": "preonly", 
            "pc_type": "lu", 
            "pc_factor_mat_solver_type": "mumps",  # use mumps solver for 3D problem
            "mat_mumps_icntl_14": 80,  # memory relaxation %
            "mat_mumps_icntl_24": 1,  # null pivot detection
        })
        return problem.solve()
