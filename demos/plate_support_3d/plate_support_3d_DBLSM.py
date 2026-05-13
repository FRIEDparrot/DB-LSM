from __future__ import annotations

import os

import ufl
from dolfinx import fem

from cellgen.benchmarks import initialize_plate_support_3d
from cellgen.mechanics import strain, stress_e
from cellgen.problems import DensityLSMOptimProblem, DensityLSMProblemConfig
from cellgen.utils import LinearSolver


class PlateSupport3DDBLSMProblem(DensityLSMOptimProblem):
    def __init__(self, config: DensityLSMProblemConfig, **kwargs):
        mat, msh, V1, V2, phi0, bcs, ds_load, design_mask = initialize_plate_support_3d(**kwargs)
        V0 = fem.functionspace(msh, ("DG", 0))
        super().__init__(
            mat=mat, msh=msh, V0=V0, V1=V1, phi0=phi0, config=config, design_mask=design_mask
        )
        self.ds_load = ds_load
        self.V2 = V2
        self.bcs = bcs

        self._mu = fem.Function(V0)
        self._lmbda = fem.Function(V0)
        self._u_sol = fem.Function(self.V2)

        u = ufl.TrialFunction(self.V2)
        v = ufl.TestFunction(self.V2)
        eps_u = strain(u)
        eps_v = strain(v)
        sigma_u = stress_e(self._mu, self._lmbda, eps_u)
        a = ufl.inner(sigma_u, eps_v) * ufl.dx
        pressure = fem.Constant(self.msh, (0.0, 0.0, -1.0e6))
        L = ufl.dot(pressure, v) * self.ds_load
        self._L_form = fem.form(L)
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)

    def compute_displacement(self, mu, lmbda) -> fem.Function:
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._mu.x.scatter_forward()
        self._lmbda.x.scatter_forward()
        self._solver.solve(self._L_form, self._u_sol)
        return self._u_sol


