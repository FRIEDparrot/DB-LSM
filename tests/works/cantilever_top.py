from dolfinx import fem, mesh
import numpy as np
import ufl
from cellgen.problems import initialize_cantilever_problem
from cellgen.top import SIMPOptimProblem, level_set_to_density
from cellgen.utils import min_mesh_size
from cellgen.mechanics import strain, stress_e
from dolfinx.fem.petsc import LinearProblem
import os

os.chdir(os.path.dirname(__file__))

class BeamProblem(SIMPOptimProblem):
    def __init__(self, vol_frac=0.4):
        mat, msh, V_phi, phi0 = initialize_cantilever_problem(L=0.7, H=0.3, elx=70, ely=30)
        self.phi0 = phi0
        h_min = min_mesh_size(msh)
        V_rho = fem.functionspace(msh, ("DG", 0))
        self.simp_rho = level_set_to_density(
            phi=self.phi0,
            V_rho=V_rho,
            vol_frac=vol_frac,
            rho_min=1e-3,
            rho_max=1.0,
            h=h_min,
            tol=1e-5,
        )
        super().__init__(
            mat, msh, V0=V_rho,
            vol_frac=vol_frac, penalty=3.0,
            filter_radius=h_min*2, backend="oc",
        )
        # create the function space for displacement
        self.V = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))
        load_boundary = mesh.locate_entities_boundary(msh, 1, lambda x:
            np.logical_and(np.isclose(x[0], 0.7), np.isclose(x[1], 0.15, atol=0.02))
        )  # load applied at the middle of the right edge
        fixed_facets = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[0], 0.0)) # left boundary is fixed
        self.bcs = [fem.dirichletbc(np.array([0.0, 0.0]), fem.locate_dofs_topological(self.V, 1, fixed_facets), self.V)]
        self.ds_load = ufl.Measure("ds", domain=msh, subdomain_data=mesh.meshtags(
            msh, 1, load_boundary,
            np.full(len(load_boundary), 1, dtype=np.int32)),
        subdomain_id=1)

    def initialize_density(self):
        rho = fem.Function(self.V0)
        rho.x.array[:] = self.simp_rho.x.array
        rho.x.scatter_forward()
        return rho, None

    def compute_displacement(self, lmbda: fem.Function, mu: fem.Function):
        # define load and boundary conditions
        traction = np.array([0.0, -100.0])  # downward force
        t = fem.Constant(self.msh, traction)

        u = ufl.TrialFunction(self.V)
        v = ufl.TestFunction(self.V)
        epsilon_u = strain(u)
        epsilon_v = strain(v)
        sigma_u = stress_e(lmbda, mu, epsilon_u)
        a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        L = ufl.inner(t, v) * self.ds_load
        problem = LinearProblem(a, L, bcs=self.bcs)
        return  problem.solve()

def beam_problem():
    problem = BeamProblem(vol_frac=0.4)
    problem.solve(max_iteration=50, filename="./simp_with_holes.xdmf")

if __name__ == "__main__":
    beam_problem()

    