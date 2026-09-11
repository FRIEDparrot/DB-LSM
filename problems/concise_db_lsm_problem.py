"""Reusable density-level-set problem with explicit boundary load terms."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from petsc4py import PETSc

from cellgen.materials import MaterialProperty
from cellgen.mechanics import strain, stress_u

from .density_levelset_problem import DensityLSMOptimProblem, DensityLSMProblemConfig

LoadTerm: TypeAlias = tuple[Sequence[float], ufl.Measure]
"""One traction vector and the boundary measure on which it acts."""


class ConciseDBLSMProblem(DensityLSMOptimProblem):
    r"""Density-level-set optimization problem with explicit load terms.

    ``sequence`` represents a single physical load state assembled as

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
        sequence: Sequence[LoadTerm],
        design_mask: np.ndarray | None = None,
    ) -> None:
        load_terms = tuple(sequence)
        if not load_terms:
            raise ValueError("sequence must contain at least one load term")

        geometric_dimension = msh.geometry.dim
        normalized_terms: list[LoadTerm] = []
        for force, measure in load_terms:
            force_vector = tuple(float(value) for value in force)
            if len(force_vector) != geometric_dimension:
                raise ValueError(
                    "each load vector must match the mesh geometric dimension "
                    f"({geometric_dimension})"
                )
            normalized_terms.append((force_vector, measure))

        self.displacement_space = displacement_space
        self.displacement_bcs = list(displacement_bcs)
        self.sequence = tuple(
            (fem.Constant(msh, force), measure)
            for force, measure in normalized_terms
        )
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
            for traction, measure in self.sequence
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
