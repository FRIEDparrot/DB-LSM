from typing import Any
from dolfinx import fem
import ufl
import numpy as np

from cellgen import LinearSolver
from cellgen.problems import SIMPOptimProblem, SIMPOptimProblemConfig
from cellgen.benchmarks import initialize_alcoa_bracket_3d
from cellgen.benchmarks.ALCOA_aircraft_bracket_3d import (
    locate_bolt_hole,
    locate_bolt_ring,
    locate_top_left,
    locate_exclude_wedge,
    locate_load_column_inside,
    locate_load_column_ring,
    locate_void_near_column,
)
from cellgen.mechanics import strain, stress_e

class AlcoaBracketSIMPProblem(SIMPOptimProblem):
    def __init__(self, config: SIMPOptimProblemConfig, **kwargs):
        mat, msh, V0, V1, V2, phi0, bcs, body_force, dx_load, design_mask = initialize_alcoa_bracket_3d(**kwargs)
        V0 = fem.functionspace(msh, ("DG", 0))  # design variable space
        self.V2 = V2 # displacement space 
        super().__init__(mat=mat, msh=msh, V0=V0, config=config, design_mask=design_mask)

        # initializethe linear solver
        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)
        self._u_sol = fem.Function(self.V2)

        u, v = ufl.TrialFunction(self.V2), ufl.TestFunction(self.V2)
        eps_u = strain(u)
        eps_v = strain(v)
        sigma_u = stress_e(self._mu, self._lmbda, eps_u)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        L = ufl.dot(body_force, v) * dx_load
        self._L_form = fem.form(L)
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)
        self._u_sol = fem.Function(self.V2) 
    
    def initialize_density(self):
        rho0 = fem.Function(self.V0)
        rho0.x.array[self.design_mask] = self.config.vol_frac
        rho0.x.scatter_forward()
        # set the initial density in the design mask 
        elem_center = self.V0.tabulate_dof_coordinates().reshape((-1, 3))
        
        in_bolt_hole = np.array(locate_bolt_hole(elem_center.T), dtype=bool)
        in_bolt_ring = np.array(locate_bolt_ring(elem_center.T), dtype=bool)
        in_top_left = np.array(locate_top_left(elem_center.T), dtype=bool)
        in_exclude_wedge = np.array(locate_exclude_wedge(elem_center.T), dtype=bool)
        in_load_column_inside = np.array(locate_load_column_inside(elem_center.T), dtype=bool)
        in_load_column_ring = np.array(locate_load_column_ring(elem_center.T), dtype=bool)
        in_void_near_column = np.array(locate_void_near_column(elem_center.T), dtype=bool)

        # set the density to 0 in the bolt hole, top left, exclude wedge, load column inside and void near column
        rho0.x.array[in_bolt_hole] = 0.0
        rho0.x.array[in_top_left] = 0.0
        rho0.x.array[in_exclude_wedge] = 0.0
        rho0.x.array[in_load_column_inside] = 0.0
        rho0.x.array[in_void_near_column] = 0.0

        # set the density to 1 in the bolt ring and  load column ring
        rho0.x.array[in_bolt_ring] = 1.0
        rho0.x.array[in_load_column_ring] = 1.0
        rho0.x.scatter_forward()
        return rho0

    def compute_displacement(self, mu: Any, lmbda: Any) -> fem.Function:
        # Create linear solver for the state equation
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._mu.x.scatter_forward()
        self._lmbda.x.scatter_forward()

        self._solver.solve(L_form=self._L_form, u=self._u_sol)
        return self._u_sol
