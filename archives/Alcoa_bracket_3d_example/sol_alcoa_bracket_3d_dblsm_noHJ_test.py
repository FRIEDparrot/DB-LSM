from cellgen import DensityLSMProblemConfig
from dolfinx import fem
import ufl
import numpy as np 
from cellgen.problems import DensityLSMOptimProblem, DensityLSMProblemConfig
from cellgen.benchmarks import initialize_alcoa_bracket_3d
from cellgen.mechanics import strain, stress_e
from cellgen.utils import LinearSolver

class TestAlcoaBracketDBLSMProblem(DensityLSMOptimProblem):
    def __init__(self, config: DensityLSMProblemConfig):
        mat, msh, V0, V1, V2, phi0, bcs, body_force, dx_load, design_mask = initialize_alcoa_bracket_3d()
        # locate phi 
        def link_conn(xx):
            return np.isclose(xx[0], 0.55, atol=0.02)
        point_coords = V1.tabulate_dof_coordinates() 
        link_marker = link_conn(point_coords.T)
        phi0.x.array[link_marker] = -1  # set the link to void  
        super().__init__(mat, msh, V0, V1, phi0, config=config, design_mask=design_mask) 
        
        # initialize the linear solver 
        self._mu = fem.Function(self.V0)
        self._lmbda = fem.Function(self.V0)

        u, v = ufl.TrialFunction(V2), ufl.TestFunction(V2)
        epsilon_u = strain(u)
        epsilon_v = strain(v)
        sigma_u = stress_e(mu=self._mu, lmbda=self._lmbda, epsilon=epsilon_u) 
        a = ufl.inner(sigma_u, epsilon_v) * ufl.dx 
        L = ufl.inner(body_force, v) * dx_load
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)
        self._L_form = fem.form(L) 
        self._u_sol = fem.Function(V2)

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._solver.solve(L_form=self._L_form, u=self._u_sol)
        return self._u_sol

def main():
    import os 
    os.chdir(os.path.dirname(__file__)) 
    vol_frac = 0.15
    vf_str = str(int(vol_frac * 100))
    config = DensityLSMProblemConfig(
        vol_frac=vol_frac,
        max_iterations=1,
        use_HJ_steps=False,
        backend_type="mma-bridged",
        result_dir=f"./test_alcoa_beam_db_vf_{vf_str}_output",
        norm_factor=3.0,
        density_iteration_prop=0.5,  # better global explorations
        heuristic_prop=0.3,  # level-set-prop = 0.2 
        mma_auxiliary_penalty=1e8,  # higher penalty for the 3D problem 
        volume_penalty=1e4,  # higher penalty for the 3D problem
        density_filter_radius=1.5,
    )
    problem = TestAlcoaBracketDBLSMProblem(config)
    problem.solve()

if __name__ == "__main__":  
    main()
