from dolfinx import fem, mesh, io
from mpi4py import MPI
import ufl
import numpy as np
import os

from cellgen import (
    DensityLSMOptimProblem, DensityLSMProblemConfig, 
    ODELSMProblem, ODELSMProblemConfig,
    SIMPOptimProblem, SIMPOptimProblemConfig,
)
from cellgen.materials import StructuralSteel
from cellgen.mechanics import strain, stress_e, strain_energy_density, mises_stress, effective_strain_energy
from cellgen.utils import LinearSolver

os.chdir(os.path.dirname(__file__))

def load_unit_cube():
    mat = StructuralSteel
    msh = mesh.create_unit_cube(comm=MPI.COMM_WORLD, nx=12, ny=12, nz=12, cell_type=mesh.CellType.hexahedron)
    V0 = fem.functionspace(msh, ("DG", 0))
    V1 = fem.functionspace(msh, ("Lagrange", 1)) 
    V2 = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))
    traction = fem.Constant(msh, (0.0, 0.0, -1e4))

    fixed_facets = mesh.locate_entities_boundary(
        msh, msh.topology.dim - 1, lambda x: x[2] < 1e-3
    )
    fixed_dofs = fem.locate_dofs_topological(
        V2, msh.topology.dim - 1, fixed_facets
    )
    bc = fem.dirichletbc(
        fem.Constant(msh, (0.0, 0.0, 0.0)),
        fixed_dofs,
        V2,
    )
    bcs = [bc]
    phi0 = fem.Function(V1)
    phi0.x.array[:] = 1
    phi0.x.scatter_forward() 

    load_bnd = mesh.locate_entities_boundary(msh, msh.topology.dim - 1, lambda x: x[2] > 0.999)
    ds_load = ufl.Measure("ds", domain=msh, subdomain_data=mesh.meshtags(
        msh, 2, load_bnd, np.full(load_bnd.shape, 1, dtype=np.int32),
    ), subdomain_id=1)
    return  mat, msh, V0, V1, V2, phi0, bcs, traction, ds_load


def test_unit_cube_strain_energy():
    mat, msh, V0, V1, V2, phi0, bcs, traction, ds_load = load_unit_cube()
    u = ufl.TrialFunction(V2)
    v = ufl.TestFunction(V2)
    eps_u = strain(u)
    eps_v = strain(v)
    sigma_u = stress_e(mat.mu, mat.lmbda, eps_u)

    a = ufl.inner(sigma_u, eps_v) * ufl.dx
    L = ufl.inner(traction, v) * ds_load
    L_form = fem.form(L)

    
    solver = LinearSolver(msh.comm, a, bcs=bcs)
    u_sol = fem.Function(V2)
    solver.solve(L_form=L_form, u=u_sol)

    rho0 = fem.Function(V0)
    rho0.x.array[:] = 0.998
    
    energy_expr = effective_strain_energy(mat.mu, mat.lmbda, rho0, u_sol, u_sol)
    energy_form = fem.form(0.5 * energy_expr)
    energy_local = fem.assemble_scalar(energy_form)
    energy = msh.comm.allreduce(energy_local, op=MPI.SUM)
    real_energy = energy

    energy_density_expr = strain_energy_density(mat.mu, mat.lmbda, u_sol, u_sol)
    energy_density = fem.Function(V0, name="strain_energy_density")
    energy_density.interpolate(fem.Expression(energy_density_expr, V0.element.interpolation_points))
    with io.XDMFFile(msh.comm, "strain_energy_density.xdmf", "w") as xdmf:
        xdmf.write_mesh(msh)
        xdmf.write_function(energy_density)

    sigma_sol = stress_e(mat.mu, mat.lmbda, strain(u_sol))
    sigma_vm_expr = mises_stress(sigma_sol)
    sigma_vm = fem.Function(V0, name="von_mises_stress")
    sigma_vm.interpolate(fem.Expression(sigma_vm_expr, V0.element.interpolation_points))
    sigma_vm_local_max = np.max(sigma_vm.x.array) if sigma_vm.x.array.size > 0 else -np.inf
    sigma_vm_max = msh.comm.allreduce(sigma_vm_local_max, op=MPI.MAX)

    print("Strain energy:", real_energy)
    print("Maximum von Mises stress:", sigma_vm_max)

class UnitCubeDBLSMProblem(DensityLSMOptimProblem):
    def __init__(self, config: DensityLSMProblemConfig):
        mat, msh, V0, V1, V2, phi0, bcs, traction, ds_load = load_unit_cube()
        super().__init__(mat, msh, V0, V1, phi0, config)
        self.ds_load = ds_load
        self.V2 = V2
        self.bcs = bcs

        # here, we pre-build the linear solver to speed up the solving process
        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)

        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)
        self._u_sol = fem.Function(self.V2)

        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        eps_u = strain(u)
        eps_v = strain(v)

        sigma_u = stress_e(self._mu, self._lmbda, eps_u)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.dot(traction, v) * self.ds_load
        self._L_form =  fem.form(L)
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)

    def compute_displacement(self, mu, lmbda) -> fem.Function:
        # Create linear solver for the state equation
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._mu.x.scatter_forward()
        self._lmbda.x.scatter_forward()
        
        self._solver.solve(self._L_form, self._u_sol)
        # self._solver.solve(self._L_form, self._u_sol)
        with io.XDMFFile(self._u_sol.function_space.mesh.comm, "u_sol_dblsm.xdmf", "w") as xdmf:
            xdmf.write_mesh(self._u_sol.function_space.mesh)
            xdmf.write_function(self._u_sol)
        return self._u_sol

class UnitCubeODELSMProblem(ODELSMProblem):
    def __init__(self, config: ODELSMProblemConfig):
        mat, msh, V0, V1, V2, phi0, bcs, traction, ds_load = load_unit_cube()
        rho0=fem.Function(V0)
        rho0.x.array[:] = 1.0
        super().__init__(mat, msh, V0, V1, rho0=rho0, phi0=phi0, config=config)
        self.ds_load = ds_load
        self.V2 = V2
        self.bcs = bcs

        # here, we pre-build the linear solver to speed up the solving process
        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)

        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)
        self._u_sol = fem.Function(self.V2)

        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        eps_u = strain(u)
        eps_v = strain(v)

        sigma_u = stress_e(self._mu, self._lmbda, eps_u)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.dot(traction, v) * self.ds_load
        self._L_form =  fem.form(L)
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)

    def compute_displacement(self, mu, lmbda) -> fem.Function:
        # Create linear solver for the state equation
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._mu.x.scatter_forward()
        self._lmbda.x.scatter_forward()
        
        self._solver.solve(self._L_form, self._u_sol)
        # self._solver.solve(self._L_form, self._u_sol)
        with io.XDMFFile(self._u_sol.function_space.mesh.comm, "u_sol_odelsm.xdmf", "w") as xdmf:
            xdmf.write_mesh(self._u_sol.function_space.mesh)
            xdmf.write_function(self._u_sol)
        return self._u_sol

class UnitCubeSIMPProblem(SIMPOptimProblem):
    def __init__(self, config: SIMPOptimProblemConfig):
        mat, msh, V0, V1, V2, phi0, bcs, traction, ds_load = load_unit_cube()
        super().__init__(mat=mat, msh=msh, V0=V0, config=config) 
        self.ds_load = ds_load
        self.V2 = V2
        self.bcs = bcs

        # here, we pre-build the linear solver to speed up the solving process
        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)

        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)
        self._u_sol = fem.Function(self.V2)

        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        eps_u = strain(u)
        eps_v = strain(v)

        sigma_u = stress_e(self._mu, self._lmbda, eps_u)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.dot(traction, v) * self.ds_load
        self._L_form =  fem.form(L)
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)

    def compute_displacement(self, mu, lmbda) -> fem.Function:
        # Create linear solver for the state equation
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._mu.x.scatter_forward()
        self._lmbda.x.scatter_forward()
        
        self._solver.solve(self._L_form, self._u_sol)
        # self._solver.solve(self._L_form, self._u_sol)
        with io.XDMFFile(self._u_sol.function_space.mesh.comm, "u_sol_simp.xdmf", "w") as xdmf:
            xdmf.write_mesh(self._u_sol.function_space.mesh)
            xdmf.write_function(self._u_sol)
        return self._u_sol

def test_dblsm_objective():
    config_low_beta = DensityLSMProblemConfig(
        vol_frac=0.9999,
        max_iterations=1,
        beta_init=8,
        beta_second=8,
        beta_max=8,
    )
    problem_low_beta = UnitCubeDBLSMProblem(config_low_beta)
    problem_low_beta.solve() 
    
    config = DensityLSMProblemConfig(
        vol_frac=0.9999,
        max_iterations=1,
        beta_init=100,
        beta_second=100,
        beta_max=100,
    )
    problem = UnitCubeDBLSMProblem(config)
    problem.solve()
    
def test_odelsm_objective():
    config = ODELSMProblemConfig(
        vol_frac=0.999,
        max_iterations=1,
        initialize_density_at_first=1.0,
    )
    problem = UnitCubeODELSMProblem(config)
    problem.solve()

def test_simp_objective():
    config = SIMPOptimProblemConfig(
        vol_frac=0.999,
        max_iterations=1,
        penalty=3.0,
    )
    problem = UnitCubeSIMPProblem(config)
    problem.solve()


if __name__ == "__main__":
    # test_unit_cube_strain_energy()
    test_dblsm_objective()
    test_odelsm_objective()
    test_simp_objective()