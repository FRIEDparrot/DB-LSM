import numpy as np
import pytest
from dolfinx import mesh
from mpi4py import MPI

from cellgen.homo import (
    CellHomogenization,
    HomogenizationVisualizer,
    effective_stiffness_sensitivity,
)
from cellgen.homo.optimization import (
    UnitCellObjectiveResult,
    UnitCellOptimProblem,
    UnitCellOptimProblemConfig,
)
from cellgen.materials import MaterialProperty
from cellgen.utils import Region, element_centroids


class _ProbeProblem(UnitCellOptimProblem):
    def compute_objective(self, effective_stiffness, stiffness_gradient, iteration):
        raise NotImplementedError


class _StiffnessProblem(UnitCellOptimProblem):
    def compute_objective(self, effective_stiffness, stiffness_gradient, iteration):
        return UnitCellObjectiveResult(
            -float(effective_stiffness[0, 0]), -stiffness_gradient[0, 0]
        )


@pytest.fixture
def setup():
    msh = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
    mat = MaterialProperty(E=1.0, nu=0.3)
    density = np.linspace(0.2, 0.8, 8)
    mask = np.ones(8, dtype=bool)
    return mat, msh, density, mask


def test_sensitivity_filter_does_not_filter_density(setup):
    mat, msh, density, mask = setup
    problem = _ProbeProblem(
        mat, msh, density, mask,
        UnitCellOptimProblemConfig(vol_frac=0.5, filter_radius=3.0, filter_type="sens_density"),
    )
    physical_gradient = np.arange(1.0, 9.0)

    np.testing.assert_allclose(problem.rho_physical, density)
    np.testing.assert_allclose(
        problem._filter_gradient(density, physical_gradient),
        problem.density_filter.apply(density * physical_gradient) / density,
    )
    np.testing.assert_allclose(problem._volume_gradient, problem.elem_vols)
    difference, gradient = problem._volume_constraint(density[mask])
    np.testing.assert_allclose(difference, np.dot(density, problem.elem_vols) / problem.total_volume - 0.5)
    np.testing.assert_allclose(gradient, problem.elem_vols / problem.total_volume)


def test_density_filter_uses_exact_adjoint(setup):
    mat, msh, density, mask = setup
    problem = _ProbeProblem(
        mat, msh, density, mask,
        UnitCellOptimProblemConfig(vol_frac=0.5, filter_radius=3.0, filter_type="sens_only"),
    )
    physical_gradient = np.arange(1.0, 9.0)
    analytical = problem._filter_gradient(density, physical_gradient)
    numerical = np.zeros_like(density)
    step = 1e-6
    for cell in range(len(density)):
        plus, minus = density.copy(), density.copy()
        plus[cell] += step
        minus[cell] -= step
        numerical[cell] = (
            np.dot(physical_gradient, problem.filter_density(plus))
            - np.dot(physical_gradient, problem.filter_density(minus))
        ) / (2 * step)
    np.testing.assert_allclose(analytical, numerical, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("filter_type", ["sens_density", "sens_only"])
def test_oc_keeps_feasible_start_at_target_volume(setup, filter_type):
    mat, msh, density, mask = setup
    problem = _ProbeProblem(
        mat, msh, density, mask,
        UnitCellOptimProblemConfig(vol_frac=0.5, backend="oc", filter_radius=3.0, filter_type=filter_type),
    )
    updated = problem._update_density(0.0, -np.linspace(1.0, 2.0, len(density)))
    volume = np.dot(problem.filter_density(updated), problem.elem_vols) / problem.total_volume
    assert abs(volume - 0.5) <= 1e-3


def test_oc_explains_unsupported_positive_sensitivities(setup):
    mat, msh, density, mask = setup
    problem = _ProbeProblem(
        mat, msh, density, mask,
        UnitCellOptimProblemConfig(vol_frac=0.5, backend="oc"),
    )
    with pytest.raises(ValueError, match="negative sensitivity"):
        problem._update_density(0.0, np.ones_like(density))


@pytest.mark.parametrize("solver_name", ["solve_ebhm", "solve_homogenization"])
def test_periodic_corrector_anchors_nearest_interior_node_without_center_node(solver_name):
    msh = mesh.create_unit_square(MPI.COMM_SELF, 3, 3)
    homo = CellHomogenization(MaterialProperty(E=1.0, nu=0.3), msh, region=Region(dim=2))
    dofs = homo._reference_dofs()

    assert len(dofs) == 1
    anchor = homo.V.tabulate_dof_coordinates()[dofs[0], :2]
    assert np.all((anchor > 0.0) & (anchor < 1.0))
    assert np.linalg.norm(anchor - 0.5) <= np.sqrt(2) / 6 + 1e-10
    stiffness, correctors = getattr(homo, solver_name)(return_u_solu=True)
    for corrector in correctors:
        np.testing.assert_allclose(corrector.x.array.reshape(-1, 2)[dofs], 0.0, atol=1e-10)
    assert np.all(np.isfinite(stiffness))
    assert np.all(np.linalg.eigvalsh(stiffness) > 0.0)
    lam, mu = homo.mat.lmbda, homo.mat.mu
    expected = np.array([[lam + 2 * mu, lam, 0.0], [lam, lam + 2 * mu, 0.0], [0.0, 0.0, mu]])
    np.testing.assert_allclose(stiffness, expected, rtol=1e-6, atol=1e-8)


def test_reference_anchor_uses_explicit_region():
    msh = mesh.create_rectangle(
        MPI.COMM_SELF, [np.array([2.0, 3.0]), np.array([4.0, 5.0])], [3, 3]
    )
    homo = CellHomogenization(
        MaterialProperty(E=1.0, nu=0.3), msh,
        region=Region(2.0, 3.0, 4.0, 5.0, dim=2),
    )
    dofs = homo._reference_dofs()
    assert len(dofs) == 1
    anchor = homo.V.tabulate_dof_coordinates()[dofs[0], :2]
    assert np.all(anchor > [2.0, 3.0])
    assert np.all(anchor < [4.0, 5.0])
    assert np.linalg.norm(anchor - [3.0, 4.0]) <= np.sqrt(2) / 3 + 1e-10
    lam, mu = homo.mat.lmbda, homo.mat.mu
    expected = np.array([[lam + 2 * mu, lam, 0.0], [lam, lam + 2 * mu, 0.0], [0.0, 0.0, mu]])
    np.testing.assert_allclose(homo.solve_ebhm(), expected, rtol=1e-6, atol=1e-8)


def test_reference_anchor_uses_exact_center_when_present():
    msh = mesh.create_unit_square(MPI.COMM_SELF, 4, 4)
    homo = CellHomogenization(MaterialProperty(E=1.0, nu=0.3), msh, region=Region(dim=2))
    dofs = homo._reference_dofs()
    assert len(dofs) == 1
    np.testing.assert_allclose(
        homo.V.tabulate_dof_coordinates()[dofs[0], :2], [0.5, 0.5], atol=1e-12
    )


def test_reference_anchor_rejects_mesh_without_interior_node():
    msh = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    homo = CellHomogenization(MaterialProperty(E=1.0, nu=0.3), msh, region=Region(dim=2))
    with pytest.raises(ValueError, match="no interior displacement node.*corner anchoring is not used"):
        homo._reference_dofs()


def test_3d_layered_center_and_corner_gauges_have_same_stiffness(monkeypatch):
    msh = mesh.create_unit_cube(MPI.COMM_SELF, 3, 3, 3)
    centers = element_centroids(msh)
    density = np.ones(len(centers))
    density[np.abs(centers[:, 0] - 0.5) < 0.16] = 0.3
    homo = CellHomogenization(
        MaterialProperty(E=1.0, nu=0.3), msh, density, Region(dim=3)
    )
    stiffness, correctors = homo.solve_ebhm(return_u_solu=True)
    dofs = homo._reference_dofs()
    assert len(dofs) == 1
    for corrector in correctors:
        np.testing.assert_allclose(corrector.x.array.reshape(-1, 3)[dofs], 0.0, atol=1e-9)
    assert 0.0 < stiffness[0, 0] < stiffness[1, 1]
    np.testing.assert_allclose(stiffness, homo.solve_homogenization(), rtol=1e-5, atol=1e-6)

    corner_homo = CellHomogenization(
        MaterialProperty(E=1.0, nu=0.3), msh, density, Region(dim=3)
    )
    coordinates = corner_homo.V.tabulate_dof_coordinates()[:, :3]
    corner_dofs = np.flatnonzero(np.all(
        np.logical_or(np.isclose(coordinates, 0.0), np.isclose(coordinates, 1.0)),
        axis=1,
    )).astype(np.int32)
    assert len(corner_dofs) == 8
    monkeypatch.setattr(corner_homo, "_reference_dofs", lambda: corner_dofs)
    corner_stiffness = corner_homo.solve_ebhm()
    np.testing.assert_allclose(stiffness, corner_stiffness, rtol=1e-5, atol=1e-6)


def test_unconverged_corrector_raises():
    class FailedSolver:
        def getConvergedReason(self):
            return -10

    class FailedProblem:
        solver = FailedSolver()

        def solve(self):
            return object()

    with pytest.raises(RuntimeError, match="corrector 2 failed to converge"):
        CellHomogenization._solve_checked(FailedProblem(), 2)


def test_homogenized_stiffness_gradient_matches_finite_difference():
    msh = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
    density = np.linspace(0.3, 0.8, 8)
    homo = CellHomogenization(
        MaterialProperty(E=1.0, nu=0.3), msh, density, Region(dim=2)
    )
    _, gradient = effective_stiffness_sensitivity(homo, density)
    cell = 3
    step = 1e-5
    plus, minus = density.copy(), density.copy()
    plus[cell] += step
    minus[cell] -= step
    homo.update_density(plus)
    stiffness_plus = homo.solve_ebhm()
    homo.update_density(minus)
    stiffness_minus = homo.solve_ebhm()
    numerical = (stiffness_plus[0, 0] - stiffness_minus[0, 0]) / (2 * step)
    np.testing.assert_allclose(gradient[0, 0, cell], numerical, rtol=2e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("backend", "filter_type"), [("oc", "sens_density"), ("mma", "sens_only")]
)
def test_one_step_unit_cell_solve(tmp_path, backend, filter_type):
    msh = mesh.create_unit_square(MPI.COMM_SELF, 3, 3)
    initial = np.full(18, 0.5)
    problem = _StiffnessProblem(
        MaterialProperty(E=1.0, nu=0.3), msh, initial, np.ones(18, dtype=bool),
        UnitCellOptimProblemConfig(
            vol_frac=0.5, backend=backend, filter_type=filter_type,
            max_iterations=1, result_dir=str(tmp_path),
        ),
    )
    result = problem.solve()
    assert np.all(np.isfinite(result.x.array))
    assert np.all((result.x.array >= 0.0) & (result.x.array <= 1.0))
    assert (tmp_path / "unit_cell_density.npy").exists()


@pytest.mark.parametrize(
    ("stiffness", "direction"),
    [
        (np.array([[8.0, 1.0, 0.6], [1.0, 3.0, -0.3], [0.6, -0.3, 1.5]]),
         np.array([0.8, 0.6])),
        (np.array([[9.0, 1.0, 0.5, 0.8, 0.0, 0.0],
                   [1.0, 6.0, 0.4, 0.0, 0.3, 0.0],
                   [0.5, 0.4, 4.0, 0.0, 0.0, 0.2],
                   [0.8, 0.0, 0.0, 2.0, 0.0, 0.0],
                   [0.0, 0.3, 0.0, 0.0, 1.8, 0.0],
                   [0.0, 0.0, 0.2, 0.0, 0.0, 1.5]]),
         np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)),
    ],
)
def test_directional_young_modulus_uses_full_compliance(stiffness, direction):
    dim = len(direction)
    viewer = HomogenizationVisualizer(CH_voigt=stiffness, dim=dim)
    if dim == 2:
        q = np.array([direction[0] ** 2, direction[1] ** 2, direction[0] * direction[1]])
        result = viewer._get_young_modulus_direction_2d(np.arctan2(direction[1], direction[0]))
    else:
        x, y, z = direction
        q = np.array([x * x, y * y, z * z, x * y, x * z, y * z])
        result = viewer._get_young_modulus_direction_3d(direction)
    expected = 1.0 / (q @ np.linalg.solve(stiffness, q))
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)


def test_3d_visualizer_voigt_order_matches_homogenization():
    stiffness = np.diag([10.0, 11.0, 12.0, 3.0, 4.0, 5.0])
    viewer = HomogenizationVisualizer(CH_voigt=stiffness, dim=3)
    assert viewer.CH_tensor[0, 1, 0, 1] == 3.0
    assert viewer.CH_tensor[0, 2, 0, 2] == 4.0
    assert viewer.CH_tensor[1, 2, 1, 2] == 5.0
    viewer._convert_tensor_to_voigt()
    np.testing.assert_array_equal(viewer.CH_voigt, stiffness)
