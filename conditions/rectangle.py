"""Scale-invariant DOLFINx condition encoding on a canonical unit square.

Physical DOLFINx problems retain their native rectangle and use DOLFINx entity
locators to resolve support facets and nodal load DOFs.  Their conditioning
fields are then mapped to [0, 1]^2 and rasterized on a fixed canonical grid
before the screened-Poisson solve.  This separates physical discretization
from the diffusion model's fixed 64-by-64-cell input representation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from dolfinx import default_scalar_type, fem, io, mesh
from mpi4py import MPI

from celldiffuse.transforms import screened_poisson_transform


@dataclass(frozen=True)
class NormalizedBoundarySupport:
    """A constrained boundary patch in normalized rectangle coordinates.

    ``axis`` chooses the boundary normal coordinate and ``coordinate`` is its
    normalized value (normally zero or one).  ``span`` applies to the other
    coordinate.  ``components`` identifies constrained displacement DOFs.
    """

    axis: int
    coordinate: float
    components: tuple[int, ...]
    span: tuple[float, float] = (0.0, 1.0)
    value: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if self.axis not in (0, 1):
            raise ValueError("axis must be 0 (x) or 1 (y)")
        if not 0.0 <= self.coordinate <= 1.0:
            raise ValueError("coordinate must lie in [0, 1]")
        if not self.components or any(component not in (0, 1) for component in self.components):
            raise ValueError("components must contain one or both of 0 and 1")
        if not 0.0 <= self.span[0] <= self.span[1] <= 1.0:
            raise ValueError("span must be an ordered interval in [0, 1]")

    def locator(self, width: float, height: float) -> Callable[[np.ndarray], np.ndarray]:
        """Create a DOLFINx boundary predicate from normalized coordinates."""
        extents = (width, height)
        other_axis = 1 - self.axis

        def predicate(points: np.ndarray) -> np.ndarray:
            normal_coordinate = points[self.axis] / extents[self.axis]
            tangent_coordinate = points[other_axis] / extents[other_axis]
            return np.isclose(normal_coordinate, self.coordinate, atol=1e-10) & (
                tangent_coordinate >= self.span[0] - 1e-10
            ) & (tangent_coordinate <= self.span[1] + 1e-10)

        return predicate


@dataclass(frozen=True)
class NormalizedNodalLoad:
    """A normalized nodal location and nondimensional total resultant."""

    coordinate: tuple[float, float]
    resultant: tuple[float, float]

    def __post_init__(self) -> None:
        if len(self.coordinate) != 2 or not all(0.0 <= value <= 1.0 for value in self.coordinate):
            raise ValueError("coordinate must be a two-dimensional point in [0, 1]^2")
        if len(self.resultant) != 2 or not np.all(np.isfinite(self.resultant)):
            raise ValueError("resultant must be a finite two-component vector")

    def locator(self, width: float, height: float) -> Callable[[np.ndarray], np.ndarray]:
        """Create the geometric DOF predicate for the specified point load."""

        def predicate(points: np.ndarray) -> np.ndarray:
            return np.isclose(points[0] / width, self.coordinate[0], atol=1e-10) & np.isclose(
                points[1] / height,
                self.coordinate[1],
                atol=1e-10,
            )

        return predicate


@dataclass(frozen=True)
class RectangleConditionSpec:
    """A physical rectangle plus canonical, normalized condition definitions.
    Spec : spectrum
    """

    width: float
    height: float
    cells: tuple[int, int]
    supports: tuple[NormalizedBoundarySupport, ...]
    nodal_loads: tuple[NormalizedNodalLoad, ...]
    canonical_cells: tuple[int, int] = (64, 64)
    screening_length: float = 0.15   # use longer screening length 

    def __post_init__(self) -> None:
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError("width and height must be positive")
        if len(self.cells) != 2 or any(count < 1 for count in self.cells):
            raise ValueError("cells must contain two positive counts")
        if len(self.canonical_cells) != 2 or any(count < 1 for count in self.canonical_cells):
            raise ValueError("canonical_cells must contain two positive counts")
        if self.screening_length <= 0.0:
            raise ValueError("screening_length must be positive")


@dataclass
class ConditionEncoding:
    """Native DOLFINx fields and their canonical screened-Poisson encoding."""

    mesh: mesh.Mesh
    scalar_space: fem.FunctionSpace
    displacement_space: fem.FunctionSpace
    displacement_bcs: list[fem.DirichletBC]
    load_dofs: list[np.ndarray]
    canonical_raw_load: np.ndarray
    canonical_screened_load: np.ndarray
    canonical_support_mask: np.ndarray
    fields: tuple[fem.Function, ...]

    def write_xdmf(self, path: str | Path) -> Path:
        """Write raw, screened, and support fields for ParaView/XDMF inspection."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with io.XDMFFile(self.mesh.comm, str(output_path), "w") as xdmf:
            xdmf.write_mesh(self.mesh)
            for field in self.fields:
                xdmf.write_function(field)
        return output_path


def _local_scalar_coordinates(V: fem.FunctionSpace) -> np.ndarray:
    """Return serial CG1 scalar DOF coordinates; training artifacts are serial."""
    if V.mesh.comm.size != 1:
        raise NotImplementedError("canonical condition encoding currently requires a serial mesh")
    count = V.dofmap.index_map.size_local
    return V.tabulate_dof_coordinates()[:count, :2]


def _canonical_indices(
    coordinates: np.ndarray,
    width: float,
    height: float,
    canonical_cells: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Map physical CG1 node coordinates to canonical row/column indices."""
    nx, ny = canonical_cells
    columns = np.rint(coordinates[:, 0] / width * nx).astype(np.int32)
    rows = np.rint(coordinates[:, 1] / height * ny).astype(np.int32)
    if np.any(columns < 0) or np.any(columns > nx) or np.any(rows < 0) or np.any(rows > ny):
        raise ValueError("DOF coordinates lie outside the declared rectangle")
    return rows, columns


def _canonical_support_nodes(
    support: NormalizedBoundarySupport,
    canonical_cells: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the canonical-grid nodes belonging to a normalized support patch."""
    nx, ny = canonical_cells
    columns, rows = np.meshgrid(
        np.arange(nx + 1, dtype=np.int32),
        np.arange(ny + 1, dtype=np.int32),
    )
    normalized_x = columns / nx
    normalized_y = rows / ny
    normal = (normalized_x, normalized_y)[support.axis]
    tangent = (normalized_y, normalized_x)[support.axis]
    mask = np.isclose(normal, support.coordinate, atol=1e-12) & (
        tangent >= support.span[0] - 1e-12
    ) & (tangent <= support.span[1] + 1e-12)
    return rows[mask], columns[mask]


def _sample_canonical_field(
    field: np.ndarray,
    coordinates: np.ndarray,
    width: float,
    height: float,
) -> np.ndarray:
    """Bilinearly sample a canonical nodal field at physical CG1 nodes."""
    rows, columns = field.shape
    y = np.clip(coordinates[:, 1] / height * (rows - 1), 0.0, rows - 1)
    x = np.clip(coordinates[:, 0] / width * (columns - 1), 0.0, columns - 1)
    row0 = np.floor(y).astype(np.int32)
    column0 = np.floor(x).astype(np.int32)
    row1 = np.minimum(row0 + 1, rows - 1)
    column1 = np.minimum(column0 + 1, columns - 1)
    wy = y - row0
    wx = x - column0
    return (
        (1.0 - wy) * (1.0 - wx) * field[row0, column0]
        + (1.0 - wy) * wx * field[row0, column1]
        + wy * (1.0 - wx) * field[row1, column0]
        + wy * wx * field[row1, column1]
    )


def _function_from_canonical(
    V: fem.FunctionSpace,
    coordinates: np.ndarray,
    field: np.ndarray,
    width: float,
    height: float,
    name: str,
    *,
    binary: bool = False,
) -> fem.Function:
    """Create a scalar CG1 DOLFINx function by sampling a canonical field."""
    function = fem.Function(V, name=name)
    values = _sample_canonical_field(
        field,
        coordinates,
        width,
        height,
    )
    function.x.array[: len(coordinates)] = (values >= 0.5) if binary else values
    function.x.scatter_forward()
    return function


def build_rectangle_condition_encoding(spec: RectangleConditionSpec) -> ConditionEncoding:
    """Resolve DOLFINx supports/nodal loads and encode them on ``[0, 1]^2``.

    The physical rectangle is meshed with ``spec.cells``.  Support facets are
    found through ``locate_entities_boundary`` and become component-wise
    Dirichlet BCs.  Nodal loads are found through ``locate_dofs_geometrical``.
    All selected node coordinates are normalized to ``[0, 1]^2`` and assigned
    to ``(canonical_ny + 1, canonical_nx + 1)`` fields before the transform.
    """
    nx, ny = spec.cells
    canonical_nx, canonical_ny = spec.canonical_cells
    msh = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [spec.width, spec.height]], dtype=np.float64),
        [nx, ny],
        cell_type=mesh.CellType.quadrilateral,
    )
    V = fem.functionspace(msh, ("Lagrange", 1))
    U = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))
    coordinates = _local_scalar_coordinates(V)
    canonical_rows, canonical_columns = _canonical_indices(
        coordinates,
        spec.width,
        spec.height,
        spec.canonical_cells,
    )

    support_mask = np.zeros((2, canonical_ny + 1, canonical_nx + 1), dtype=np.float64)
    displacement_bcs: list[fem.DirichletBC] = []
    facet_dimension = msh.topology.dim - 1
    for support in spec.supports:
        facets = mesh.locate_entities_boundary(
            msh,
            facet_dimension,
            support.locator(spec.width, spec.height),
        )
        if facets.size == 0:
            raise ValueError("support selector did not resolve any boundary facets")
        support_rows, support_columns = _canonical_support_nodes(
            support,
            spec.canonical_cells,
        )
        for component in support.components:
            support_mask[component, support_rows, support_columns] = 1.0
            displacement_dofs = fem.locate_dofs_topological(U.sub(component), facet_dimension, facets)
            displacement_bcs.append(
                fem.dirichletbc(
                    default_scalar_type(support.value[component]),
                    displacement_dofs,
                    U.sub(component),
                )
            )

    raw_load = np.zeros((2, canonical_ny + 1, canonical_nx + 1), dtype=np.float64)
    load_dofs: list[np.ndarray] = []
    for load in spec.nodal_loads:
        selected_dofs = fem.locate_dofs_geometrical(
            V,
            load.locator(spec.width, spec.height),
        )
        if selected_dofs.size == 0:
            raise ValueError("nodal load selector did not resolve a CG1 node")
        load_dofs.append(selected_dofs)
        for component, value in enumerate(load.resultant):
            raw_load[
                component,
                canonical_rows[selected_dofs],
                canonical_columns[selected_dofs],
            ] += value / selected_dofs.size

    screened_load = screened_poisson_transform(
        raw_load,
        length_scale=spec.screening_length,
        grid_spacing=(1.0 / canonical_ny, 1.0 / canonical_nx),
    )
    field_specs = (
        ("raw_load_x", raw_load[0], False),
        ("raw_load_y", raw_load[1], False),
        ("screened_load_x", screened_load[0], False),
        ("screened_load_y", screened_load[1], False),
        ("support_x", support_mask[0], True),
        ("support_y", support_mask[1], True),
    )
    fields = tuple(
        _function_from_canonical(
            V,
            coordinates,
            field,
            spec.width,
            spec.height,
            name,
            binary=binary,
        )
        for name, field, binary in field_specs
    )
    return ConditionEncoding(
        mesh=msh,
        scalar_space=V,
        displacement_space=U,
        displacement_bcs=displacement_bcs,
        load_dofs=load_dofs,
        canonical_raw_load=raw_load,
        canonical_screened_load=screened_load,
        canonical_support_mask=support_mask,
        fields=fields,
    )
