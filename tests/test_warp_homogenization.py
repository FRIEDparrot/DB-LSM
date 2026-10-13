"""Agreement, sensitivity, and supported-geometry contracts for Warp FE."""
import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

from cellgen.homo.cell_homo import CellHomogenization, effective_stiffness_sensitivity
from cellgen.materials import MaterialProperty
from cellgen.utils import Region


def make_problem(backend, device="cpu", counts=(3, 3, 3), lower=(0., 0., 0.), upper=(1., 1., 1.)):
    if backend == "warp":
        wp = pytest.importorskip("warp", reason="optional warp-lang is unavailable")
        if device.startswith("cuda") and not wp.is_cuda_available():
            pytest.skip("Warp CUDA tests require an available NVIDIA GPU")
    msh = mesh.create_box(MPI.COMM_SELF, [lower, upper], counts, cell_type=mesh.CellType.hexahedron)
    return CellHomogenization(MaterialProperty(E=2.3, nu=.27), msh,
                              region=Region(np.r_[lower, upper], dim=3), penalty=3.,
                              rho_min=1e-3, backend=backend, device=device,
                              solver_rtol=1e-10)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("uniform", [True, False])
def test_warp_full_tensor_and_sensitivity(device, uniform):
    pytest.importorskip("warp")
    reference = make_problem("dolfinx")
    candidate = make_problem("warp", device)
    rho = np.full(27, .7) if uniform else np.random.default_rng(7).uniform(.2, 1., 27)
    expected, expected_gradient = effective_stiffness_sensitivity(reference, rho)
    actual, gradient = effective_stiffness_sensitivity(candidate, rho)
    np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=1e-9)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=3e-6, atol=1e-9)
    assert gradient.shape == (6, 6, 27)
    assert max(candidate.last_solver_stats["relative_residuals"]) < 1e-8
    h = 1e-5
    plus, minus = rho.copy(), rho.copy()
    plus[5] += h
    minus[5] -= h
    candidate.update_density(plus)
    cplus = candidate.solve_ebhm()
    candidate.update_density(minus)
    cminus = candidate.solve_ebhm()
    np.testing.assert_allclose((cplus-cminus)/(2*h), gradient[:, :, 5], rtol=2e-5, atol=1e-9)


def test_warp_shifted_anisotropic_box_and_correctors():
    reference = make_problem("dolfinx", counts=(2, 3, 4), lower=(-2., 3., 1.), upper=(1., 5., 2.))
    candidate = make_problem("warp", "cuda:0", counts=(2, 3, 4), lower=(-2., 3., 1.), upper=(1., 5., 2.))
    rho = np.random.default_rng(11).uniform(.3, .9, 24)
    reference.update_density(rho)
    candidate.update_density(rho)
    expected, fields = reference.solve_ebhm(True)
    actual, warp_fields = candidate.solve_ebhm(True)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-9)
    for expected_u, actual_u in zip(fields, warp_fields):
        assert isinstance(actual_u, fem.Function)
        np.testing.assert_allclose(actual_u.x.array, expected_u.x.array, atol=1e-7, rtol=1e-5)


def test_warp_rejects_unsupported_cells_and_degree():
    msh = mesh.create_unit_cube(MPI.COMM_SELF, 2, 2, 2)
    with pytest.raises(NotImplementedError, match="hexahed"):
        CellHomogenization(MaterialProperty(E=1., nu=.3), msh, backend="warp")
    msh = mesh.create_unit_cube(MPI.COMM_SELF, 2, 2, 2, cell_type=mesh.CellType.hexahedron)
    with pytest.raises(NotImplementedError, match="degree"):
        CellHomogenization(MaterialProperty(E=1., nu=.3), msh, backend="warp", degree=2)


def test_multigrid_agreement_symmetry_and_positive_form():
    wp = pytest.importorskip("warp", reason="optional warp-lang is unavailable")
    reference = make_problem("dolfinx", counts=(4, 4, 4))
    candidate = make_problem("warp", "cuda:0", counts=(4, 4, 4))
    rho = np.random.default_rng(13).uniform(.1, 1., 64)
    expected, expected_gradient = effective_stiffness_sensitivity(reference, rho)
    actual, gradient = effective_stiffness_sensitivity(candidate, rho)
    np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=1e-9)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=3e-6, atol=1e-9)
    assert candidate.last_solver_stats["multigrid_levels"] == 2
    core = candidate._warp_adapter.core
    rng = np.random.default_rng(14)
    a = wp.array(rng.normal(size=(64, 3)), dtype=wp.vec3d, device=core.device)
    b = wp.array(rng.normal(size=(64, 3)), dtype=wp.vec3d, device=core.device)
    ma, mb = wp.empty_like(a), wp.empty_like(b)
    core._precondition(a, a, ma, wp.float64(1.), wp.float64(0.))
    core._precondition(b, b, mb, wp.float64(1.), wp.float64(0.))
    av, bv, mav, mbv = a.numpy(), b.numpy(), ma.numpy(), mb.numpy()
    np.testing.assert_allclose(np.sum(av*mbv), np.sum(bv*mav), rtol=1e-10, atol=1e-9)
    assert np.sum(av*mav) > 0
    h = 1e-5
    plus, minus = rho.copy(), rho.copy()
    plus[9] += h
    minus[9] -= h
    candidate.update_density(plus)
    cp = candidate.solve_ebhm()
    candidate.update_density(minus)
    cm = candidate.solve_ebhm()
    np.testing.assert_allclose((cp-cm)/(2*h), gradient[:, :, 9], rtol=2e-5, atol=1e-9)


def test_warp_bulk_optimization_preserves_volume_and_fields(tmp_path):
    wp = pytest.importorskip("warp", reason="optional warp-lang is unavailable")
    if not wp.is_cuda_available():
        pytest.skip("Warp CUDA tests require an available NVIDIA GPU")
    from cellgen.homo.optimization import UnitCellOptimProblemConfig
    from cellgen.homo.property_optimization import BulkModulusOptimizationProblem
    candidate = make_problem("warp", "cuda:0", counts=(4, 4, 4))
    config = UnitCellOptimProblemConfig(vol_frac=.5, max_iterations=2, backend="oc",
        homogenization_backend="warp", homogenization_device="cuda:0",
        solver_rtol=1e-9, penalty=3., rho_min=1e-3, volume_tolerance=1e-9,
        convergence_tolerance=0., result_dir=str(tmp_path))
    rho = np.full(64, .5)
    problem = BulkModulusOptimizationProblem(candidate.mat, candidate.msh, rho,
                                            np.ones(64, dtype=bool), config)
    result = problem.solve()
    assert isinstance(result, fem.Function)
    assert problem.last_solve_iterations == 2
    assert problem.homogenization.last_solver_stats["backend"] == "warp"
    assert len(problem.property_history) == 2
    for record in problem.solve_history:
        assert abs(record["volume_fraction"]-.5) < 1e-8
    np.testing.assert_allclose(result.x.array, problem.rho_physical)
    assert (tmp_path/config.result_filename).is_file()
