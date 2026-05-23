from dolfinx import fem
import ufl

from cellgen.problems import DensityLSMOptimProblem, DensityLSMProblemConfig
from cellgen.benchmarks import initialize_alcoa_bracket_3d
from cellgen.mechanics import strain, stress_e
from cellgen.utils import LinearSolver


class AlcoaBeamDBLSMConfig(DensityLSMOptimProblem):
    def __init__(self, config: DensityLSMProblemConfig):
        mat, msh, V0, V1, V2, phi0, bcs, ds_load, design_mask = initialize_alcoa_bracket_3d()
        super().__init__(mat, msh, V0, V1, phi0, config=config, design_mask=design_mask) 
        self.V2 = V2 
        # initialize the linear solver  

        self._mu = fem.Function(self.V0)
        self._lmbda = fem.Function(self.V0) 
        
        # apply a surface traction on the ring  
        traction = fem.Constant(self.msh, (0.0, 0.0, -1e5))   # this should also be adjusted

        u, v = ufl.TrialFunction(self.V2), ufl.TestFunction(self.V2)
        epsilon_u = strain(u)
        epsilon_v = strain(v) 
        sigma_u = stress_e(mu=self._mu, lmbda=self._lmbda, epsilon=epsilon_u) 
        a = ufl.inner(sigma_u, epsilon_v) * ufl.dx 
        L = ufl.inner(traction, v) * ds_load
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)
        self._L_form = fem.form(L) 
        self._u_sol = fem.Function(self.V2)

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._solver.solve(L_form=self._L_form, u=self._u_sol)
        return self._u_sol

def main():
    config = DensityLSMProblemConfig(
        vol_frac=0.3,
        max_iterations=100,
        backend_type="mma-bridged",
        result_dir="./alcoa_beam_dblsm_output",
        norm_factor=3.0,
        mma_auxiliary_penalty=2e8,  # higher penalty for the 3D problem 
    )
    problem = AlcoaBeamDBLSMConfig(config)
    problem.solve()

if __name__ == "__main__":
    main()