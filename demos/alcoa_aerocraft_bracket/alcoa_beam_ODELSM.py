import numpy as np
from dolfinx import fem
import ufl

from cellgen import LinearSolver
from cellgen.benchmarks import initialize_alcoa_bracket_3d
from cellgen.benchmarks.ALCOA_aircraft_bracket_3d import (
    locate_bolt_hole,
    locate_bolt_ring,
    locate_exclude_wedge,
    locate_load_column_inside,
    locate_load_column_ring,
    locate_top_left,
    locate_void_near_column,
)
from cellgen.mechanics import strain, stress_e
from cellgen.problems import ODELSMProblem, ODELSMProblemConfig

class AlcoaBeamODELSMProblem(ODELSMProblem):
    def __init__(self, config: ODELSMProblemConfig, **kwargs):
        mat, msh, V0, V1, V2, phi0, bcs, body_force, dx_load, design_mask = initialize_alcoa_bracket_3d(**kwargs)
        rho0 = fem.Function(V0, name="rho0")
        rho0.x.array[design_mask] = config.vol_frac

        elem_center = V0.tabulate_dof_coordinates().reshape((-1, 3))
        in_bolt_hole = np.array(locate_bolt_hole(elem_center.T), dtype=bool)
        in_bolt_ring = np.array(locate_bolt_ring(elem_center.T), dtype=bool)
        in_top_left = np.array(locate_top_left(elem_center.T), dtype=bool)
        in_exclude_wedge = np.array(locate_exclude_wedge(elem_center.T), dtype=bool)
        in_load_column_inside = np.array(locate_load_column_inside(elem_center.T), dtype=bool)
        in_load_column_ring = np.array(locate_load_column_ring(elem_center.T), dtype=bool)
        in_void_near_column = np.array(locate_void_near_column(elem_center.T), dtype=bool)

        rho0.x.array[in_bolt_hole] = 0.0
        rho0.x.array[in_top_left] = 0.0
        rho0.x.array[in_exclude_wedge] = 0.0
        rho0.x.array[in_load_column_inside] = 0.0
        rho0.x.array[in_void_near_column] = 0.0
        rho0.x.array[in_bolt_ring] = 1.0
        rho0.x.array[in_load_column_ring] = 1.0
        rho0.x.scatter_forward()

        super().__init__(
            mat=mat,
            msh=msh,
            V0=V0,
            V1=V1,
            rho0=rho0,
            phi0=phi0,
            config=config,
            design_mask=design_mask,
        )

        self.V2 = V2
        self.bcs = bcs

        self._mu = fem.Function(V0, name="mu")
        self._lmbda = fem.Function(V0, name="lmbda")
        self._u_sol = fem.Function(V2, name="u_sol")

        u = ufl.TrialFunction(V2)
        v = ufl.TestFunction(V2)
        eps_u = strain(u)
        eps_v = strain(v)
        sigma_u = stress_e(mu=self._mu, lmbda=self._lmbda, epsilon=eps_u)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.inner(body_force, v) * dx_load
        self._L_form = fem.form(L)
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._mu.x.scatter_forward()
        self._lmbda.x.scatter_forward()

        self._solver.solve(L_form=self._L_form, u=self._u_sol)
        return self._u_sol
