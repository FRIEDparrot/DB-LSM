"""Reproducible backend comparison and volume-constrained bulk optimization.

Execute in a DB-LSM workspace with its root on PYTHONPATH. Each process uses
one backend; run processes sequentially when collecting comparison timings.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
import cellgen
from dolfinx import mesh
from mpi4py import MPI

from cellgen.homo.cell_homo import CellHomogenization, effective_stiffness_sensitivity
from cellgen.homo.optimization import UnitCellOptimProblemConfig
from cellgen.homo.property_optimization import BulkModulusOptimizationProblem
from cellgen.materials import MaterialProperty
from cellgen.mechanics.homogenized import bulk_modulus, shear_modulus
from cellgen.mechanics.hashin_shtrikman import hashin_shtrikman_upper_moduli_3d
from cellgen.utils import element_centroids


def json_value(value):
    """Convert numerical diagnostics into JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def write_json(path, data):
    """Atomically publish partial progress as well as final results."""
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(data, indent=2, default=json_value), encoding='utf-8')
    temporary.replace(path)


def synchronize(backend):
    """Include outstanding Warp work in elapsed GPU timings."""
    if backend == 'warp':
        import warp as wp
        wp.synchronize()


def solver_kwargs(args):
    """Build explicit solver settings without changing default tolerances."""
    if args.backend == 'warp':
        return dict(backend='warp', device=args.device,
                    solver_rtol=args.rtol, solver_maxiter=args.max_solver_iterations)
    if 'solver_config' in inspect.signature(CellHomogenization).parameters:
        from cellgen.utils.petsc_solver import LinearSolverConfig
        return dict(solver_config=LinearSolverConfig(
            backend=args.backend, rtol=args.rtol,
            max_iterations=args.max_solver_iterations, amgx_library=args.amgx_library))
    if args.backend != 'cpu':
        raise RuntimeError('Requested backend is unavailable in this CellGen checkout')
    # Keep the original implementation intact while matching comparison rtol.
    from cellgen.homo import cell_homo
    original = cell_homo.MPCProblem
    def configured_problem(*positional, **keywords):
        keywords['petsc_options'] = {
            **keywords.get('petsc_options', {}), 'ksp_rtol': args.rtol,
            'ksp_atol': 1e-12, 'ksp_max_it': args.max_solver_iterations,
        }
        return original(*positional, **keywords)
    cell_homo.MPCProblem = configured_problem
    return {}


def config_kwargs(args, kwargs):
    """Pass the selected FEM backend through the existing optimizer config."""
    if args.backend == 'warp':
        return dict(homogenization_backend='warp', homogenization_device=args.device,
                    solver_rtol=args.rtol, solver_maxiter=args.max_solver_iterations)
    if 'solver_config' in UnitCellOptimProblemConfig.__dataclass_fields__:
        return dict(solver_config=kwargs['solver_config'])
    return {}


def seed_density(case, points, floor):
    """Sample solid, smooth heterogeneous, or central-cavity densities."""
    if case == 'solid':
        return np.ones(len(points))
    if case == 'smooth':
        angles = 2*np.pi*points
        return 0.55 + 0.15*np.sin(angles[:, 0])*np.cos(angles[:, 1])*np.sin(angles[:, 2])
    if case == 'sphere':
        return np.where(np.linalg.norm(points - 0.5, axis=1) < 1/3, floor, 1.0)
    raise ValueError(case)


def calibrate_volume(seed, weights, target, floor):
    """Shift and clip the seed to the exact filtered material volume."""
    lower, upper = floor - np.max(seed), 1.0 - np.min(seed)
    for _ in range(80):
        middle = (lower + upper)/2
        if np.dot(np.clip(seed + middle, floor, 1), weights) < target:
            lower = middle
        else:
            upper = middle
    return np.clip(seed + (lower + upper)/2, floor, 1)


def save_density(path, points, resolution, raw, physical, initial, iteration):
    """Store DG0 fields alongside explicitly mapped [Nx, Ny, Nz] voxel fields."""
    indices = np.floor(points*resolution).astype(int)
    flat = np.ravel_multi_index(indices.T, (resolution,)*3)
    if len(np.unique(flat)) != resolution**3:
        raise ValueError('The mesh must contain one element per voxel')
    def grid(values):
        volume = np.empty((resolution,)*3)
        volume[tuple(indices.T)] = values
        return volume
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, raw_density=raw, physical_density=physical,
                        raw_grid=grid(raw), physical_grid=grid(physical),
                        initial_grid=grid(initial), iteration=iteration)
    temporary.replace(path)


def run(args):
    """Record cold/warm full sensitivity timings or a complete optimizer run."""
    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    kwargs = solver_kwargs(args)
    msh = mesh.create_box(MPI.COMM_SELF, [[0, 0, 0], [1, 1, 1]],
                          [args.resolution]*3, cell_type=mesh.CellType.hexahedron)
    points = element_centroids(msh)
    seed = seed_density(args.case, points, args.rho_min)
    package_root = Path(cellgen.__file__).resolve().parent
    data = dict(status='running', settings=vars(args).copy(), pid=os.getpid(),
                cellgen_source=str(package_root),
                cellgen_commit=subprocess.check_output(
                    ['git', 'rev-parse', 'HEAD'], cwd=package_root,
                    text=True).strip(), results=[])
    data['cellgen_dirty'] = subprocess.check_output(
        ['git', '-c', 'core.autocrlf=true', 'status', '--short'], cwd=package_root, text=True).strip()
    data['source_sha256'] = {
        name: hashlib.sha256((package_root/name).read_bytes()).hexdigest()
        for name in ['homo/cell_homo.py', 'homo/optimization.py', 'utils/petsc_solver.py',
                     'utils/amgx_solver.py', 'homo/corrector_solver.py',
                     'mechanics/warp_elasticity.py', 'homo/warp_adapter.py']
        if (package_root/name).exists()
    }
    data['process_snapshot'] = '\n'.join(subprocess.check_output(
        ['ps', '-eo', 'pid,pcpu,comm', '--sort=-pcpu'], text=True).splitlines()[:7])
    data['settings']['output'] = str(args.output)
    data['cpu_threads'] = {key: os.environ.get(key) for key in
                           ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS']}
    data['gpu'] = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name,memory.total,memory.free,compute_cap',
         '--format=csv'], text=True).strip()
    write_json(args.output/'result.json', data)

    if args.mode == 'evaluate':
        homo = CellHomogenization(MaterialProperty(E=1, nu=0.3), msh, rho0=seed,
            penalty=args.penalty, rho_min=args.rho_min, **kwargs)
        data['construction_seconds'] = time.perf_counter()-start
        for repeat in range(args.repeats):
            synchronize(args.backend)
            timer = time.perf_counter()
            C, dC = effective_stiffness_sensitivity(homo, seed)
            synchronize(args.backend)
            elapsed = time.perf_counter()-timer
            if not np.all(np.isfinite(C)) or not np.all(np.isfinite(dC)):
                raise RuntimeError('Nonfinite homogenized stiffness or sensitivities')
            record = dict(repeat=repeat, cold=repeat == 0, elapsed_seconds=elapsed,
                bulk_modulus=float(bulk_modulus(C)), shear_modulus=float(shear_modulus(C)),
                symmetry_error=float(np.linalg.norm(C-C.T)),
                minimum_eigenvalue=float(np.linalg.eigvalsh(C).min()),
                solver_stats=getattr(homo, 'last_solver_stats', None))
            data['results'].append(record)
            np.save(args.output/'stiffness.npy', C)
            np.save(args.output/'stiffness_sensitivity.npy', dC)
            print(json.dumps(record, default=json_value), flush=True)
            write_json(args.output/'result.json', data)
    else:
        class TimedBulkProblem(BulkModulusOptimizationProblem):
            def optim_target(self, density, iteration):
                self._iteration_start = time.perf_counter()
                synchronize(args.backend)
                timer = time.perf_counter()
                result = super().optim_target(density, iteration)
                synchronize(args.backend)
                self._objective_elapsed = time.perf_counter()-timer
                return result

            def _format_iteration(self, iteration, result, change):
                synchronize(args.backend)
                record = dict(iteration=iteration,
                    bulk_modulus=float(result.metrics['bulk_modulus']),
                    density_change=float(change),
                    physical_volume=float(np.dot(self.rho_physical, self.elem_vols)/self.total_volume),
                    objective_seconds=self._objective_elapsed,
                    iteration_seconds=time.perf_counter()-self._iteration_start,
                    solver_stats=getattr(self.homogenization, 'last_solver_stats', None))
                data['results'].append(record)
                write_json(args.output/'result.json', data)
                if iteration % 10 == 0:
                    save_density(args.output/'density.npz', points, args.resolution,
                        self.rho_design, self.rho_physical, initial, iteration)
                return super()._format_iteration(iteration, result, change)

        cfg = UnitCellOptimProblemConfig(vol_frac=args.volume,
            max_iterations=args.iterations, backend='oc', oc_method='bisection',
            penalty=args.penalty, rho_min=args.rho_min, filter_type='sens_only',
            filter_radius=1.2, move_limit=0.1, volume_tolerance=1e-8,
            convergence_tolerance=args.density_tolerance,
            result_dir=str(args.output), **config_kwargs(args, kwargs))
        problem = TimedBulkProblem(MaterialProperty(E=1, nu=0.3), msh,
            np.full(args.resolution**3, args.volume), np.ones(len(points), dtype=bool), cfg)
        design = calibrate_volume(seed, problem._volume_gradient,
                                  args.volume*problem.total_volume, args.rho_min)
        problem.rho0 = design.copy()
        problem.rho_design = design.copy()
        problem.rho_physical = problem.filter_density(design)
        initial = problem.rho_physical.copy()
        data['construction_seconds'] = time.perf_counter()-start
        initial_timer = time.perf_counter()
        problem.homogenization.update_density(initial)
        initial_C = problem.homogenization.solve_ebhm()
        synchronize(args.backend)
        data['initial_property_seconds'] = time.perf_counter()-initial_timer
        data['initial_bulk'] = float(bulk_modulus(initial_C))
        data['initial_volume'] = float(np.dot(initial, problem.elem_vols)/problem.total_volume)
        save_density(args.output/'density.npz', points, args.resolution,
                     design, initial, initial, 0)
        write_json(args.output/'result.json', data)
        timer = time.perf_counter()
        problem.solve()
        synchronize(args.backend)
        data['optimization_seconds'] = time.perf_counter()-timer
        final_timer = time.perf_counter()
        problem.homogenization.update_density(problem.rho_physical)
        C = problem.homogenization.solve_ebhm()
        synchronize(args.backend)
        data['final_property_seconds'] = time.perf_counter()-final_timer
        data['final_bulk'] = float(bulk_modulus(C))
        data['final_shear'] = float(shear_modulus(C))
        data['final_volume'] = float(np.dot(problem.rho_physical, problem.elem_vols)/problem.total_volume)
        data['converged'] = problem.last_solve_converged
        data['iterations_completed'] = problem.last_solve_iterations
        data['density_change'] = problem.last_solve_density_change
        data['stopping_reason'] = 'density tolerance' if problem.last_solve_converged else 'iteration limit'
        data['hs_bulk_upper'] = float(hashin_shtrikman_upper_moduli_3d(
            1, 0.3, args.volume, weak_phase_ratio=args.rho_min)[0])
        data['final_solver_stats'] = getattr(problem.homogenization, 'last_solver_stats', None)
        np.save(args.output/'stiffness.npy', C)
        save_density(args.output/'density.npz', points, args.resolution,
            problem.rho_design, problem.rho_physical, initial, problem.last_solve_iterations)
        if abs(data['final_volume']-args.volume) > 1e-6:
            raise RuntimeError('Final physical material volume failed validation')
    data['elapsed_seconds'] = time.perf_counter()-start
    data['peak_process_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    data['status'] = 'complete'
    write_json(args.output/'result.json', data)
    print(f"Completed {args.backend}: {data['elapsed_seconds']:.3f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'amgx', 'petsc_amgx', 'warp'], required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--amgx-library')
    parser.add_argument('--mode', choices=['evaluate', 'optimize'], default='evaluate')
    parser.add_argument('--case', choices=['solid', 'smooth', 'sphere'], default='sphere')
    parser.add_argument('--resolution', type=int, default=16)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--iterations', type=int, default=100)
    parser.add_argument('--density-tolerance', type=float, default=1e-3)
    parser.add_argument('--volume', type=float, default=0.4)
    parser.add_argument('--penalty', type=float, default=3)
    parser.add_argument('--rho-min', type=float, default=1e-4)
    parser.add_argument('--rtol', type=float, default=1e-8)
    parser.add_argument('--max-solver-iterations', type=int, default=5000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.resolution < 2 or args.repeats < 1 or args.iterations < 1:
        parser.error('Require resolution >= 2 and positive repeat/iteration counts')
    run(args)


if __name__ == '__main__':
    main()
