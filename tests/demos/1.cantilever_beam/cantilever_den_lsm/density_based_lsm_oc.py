from dolfinx import fem
import ufl
from dolfinx.fem.petsc import LinearProblem
import os

from cellgen.mechanics import strain, stress_e
from cellgen.problems import initialize_cantilever_problem
from cellgen.top import DensityLevelSetOptimProblem

os.chdir(os.path.dirname(__file__))

# global parameters + region load definition
elx, ely = 100, 50    # elements in x and y direction

class MyBeamProblem(DensityLevelSetOptimProblem):
    def __init__(self):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_problem(
            L=1.0, H=0.5, elx=elx, ely=ely, hole_x=1, hole_y=1
        )
        super().__init__(mat, msh, V_phi=V1, phi0=phi0, vol_frac=0.4, penalty=3.0)
        self.f = fem.Constant(msh, (0.0, 0.0)) # body force = density * gravity, here we give small value
        self.traction = fem.Constant(msh, (0.0, -1.5e6)) # transaction force  1.5e6        self.ds_load = ds_load
        self.V2 = V2
        self.bcs = bcs
        self.ds_load = ds_load

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        u = ufl.TrialFunction(self.V2)  # displacement field
        v = ufl.TestFunction(self.V2)
        epsilon_v = strain(v)
        epsilon_u = strain(u)
        sigma_u = stress_e(mu=mu, lmbda=lmbda, epsilon=epsilon_u)

        # compute a and L (since we don't remove ds_load, use it)
        a = ufl.inner(sigma_u, epsilon_v) * ufl.dx
        L = ufl.inner(self.traction, v) * self.ds_load  # rho * g * dx + f * v * ds

        problem = LinearProblem(a, L, petsc_options_prefix="fem", bcs=self.bcs)
        u_sol = problem.solve()
        return u_sol

def main():
    problem = MyBeamProblem()
    print("Begin Density level set optimization")
    problem.solve(filename="density-lsm-poor-condition.xdmf", max_epoch=200)

if __name__ == "__main__":
    main()
