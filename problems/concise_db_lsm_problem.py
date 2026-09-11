"""Reusable density-level-set problem with explicit boundary load terms."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from petsc4py import PETSc

from cellgen.materials import MaterialProperty
from cellgen.mechanics import strain, stress_u

from .density_levelset_problem import DensityLSMOptimProblem, DensityLSMProblemConfig


class ConciseDBLSMProblem(DensityLSMOptimProblem):
    r"""Density-level-set optimization problem with explicit load terms.

    ``loads`` and ``load_bnds`` represent a single physical load state
    assembled as

    .. math::
        L(v) = \sum_i \int_{\Gamma_i} f_i \cdot v\,ds_i.

    Each load term is kept explicit so different tractions can act on
    different boundary measures. ``mat`` is supplied by the caller rather
    than selected by this reusable problem.
    """

    def __init__(
        self,
        mat: MaterialProperty,
        msh: mesh.Mesh,
        V0: fem.FunctionSpace,
        V1: fem.FunctionSpace,
        phi0: fem.Function,
        config: DensityLSMProblemConfig,
        displacement_space: fem.FunctionSpace,
        displacement_bcs: Sequence[fem.DirichletBC],
        loads: Sequence[Sequence[float]],
        load_bnds: Sequence[ufl.Measure],
        design_mask: np.ndarray | None = None,
    ) -> None:
        normalized_loads = tuple(
            tuple(float(value) for value in force) for force in loads
        )
        normalized_load_bnds = tuple(load_bnds)
        if not normalized_loads:
            raise ValueError("loads must contain at least one load vector")
        if len(normalized_loads) != len(normalized_load_bnds):
            raise ValueError("loads and load_bnds must have the same length")

        geometric_dimension = msh.geometry.dim
        for force_vector in normalized_loads:
            if len(force_vector) != geometric_dimension:
                raise ValueError(
                    "each load vector must match the mesh geometric dimension "
                    f"({geometric_dimension})"
                )

        self.displacement_space = displacement_space
        self.displacement_bcs = list(displacement_bcs)
        self.loads = tuple(fem.Constant(msh, force) for force in normalized_loads)
        self.load_bnds = normalized_load_bnds
        super().__init__(
            mat=mat,
            msh=msh,
            V0=V0,
            V1=V1,
            phi0=phi0,
            config=config,
            design_mask=design_mask,
        )

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function) -> fem.Function:
        """Solve the elasticity state for the explicitly summed load terms."""
        trial = ufl.TrialFunction(self.displacement_space)
        test = ufl.TestFunction(self.displacement_space)
        stiffness_form = fem.form(
            ufl.inner(stress_u(mu, lmbda, trial), strain(test)) * ufl.dx
        )
        load_forms = [
            fem.form(ufl.dot(traction, test) * measure)
            for traction, measure in zip(
                self.loads, self.load_bnds, strict=True
            )
        ]

        matrix = petsc.assemble_matrix(stiffness_form, bcs=self.displacement_bcs)
        matrix.assemble()
        rhs = petsc.assemble_vector(load_forms[0])
        try:
            for load_form in load_forms[1:]:
                term_rhs = petsc.assemble_vector(load_form)
                try:
                    rhs.axpy(1.0, term_rhs)
                finally:
                    term_rhs.destroy()

            petsc.apply_lifting(rhs, [stiffness_form], [self.displacement_bcs])
            rhs.ghostUpdate(
                addv=PETSc.InsertMode.ADD_VALUES,
                mode=PETSc.ScatterMode.REVERSE,
            )
            petsc.set_bc(rhs, self.displacement_bcs)

            solution = matrix.createVecRight()
            solver = PETSc.KSP().create(self.msh.comm)
            try:
                solver.setOperators(matrix)
                solver.setType("preonly")
                solver.getPC().setType("lu")
                solver.solve(rhs, solution)
                if solver.getConvergedReason() <= 0:
                    raise RuntimeError("concise DB-LSM displacement solve did not converge")
                solution.ghostUpdate(
                    addv=PETSc.InsertMode.INSERT_VALUES,
                    mode=PETSc.ScatterMode.FORWARD,
                )
                displacement = fem.Function(self.displacement_space)
                petsc.assign(solution, displacement)
                return displacement
            finally:
                solver.destroy()
                solution.destroy()
        finally:
            rhs.destroy()
            matrix.destroy()
