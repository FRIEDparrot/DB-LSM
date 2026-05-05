NEVER CREATE REDUNDANT md file unless I clearly specify.

NOT Run ANY TEST SCRIT unless I clearly specify, since the environment is wsl conda, 
    so might need to run `wsl` then `conda activate base` to run the script. 

If the current environment is wsl, when run the test, always include the 
    current project directory in the PYTHONPATH, so that it can import the local package. 

## TOP RULE 
never modify the file under `archives` folder

## Codebase orientation
- `cellgen/` hosts the FEniCSx-based topology optimization code; key pieces are `top/` (density/level-set routines), `optim/` (OC backend), `filters/` (Helmholtz, distance, projection), `sdf/` (level-set utilities), and `materials/` (MaterialProperty definitions).
- `cellgen/top/density_levelset_problem.py` implements the hybrid problem; `log_epoch` lives on the problem (protocol-enforced) and records stage, method, plateau flag, mnd/gsr, objective `J`, elapsed time, and iteration into `OptimizationHistory` while printing a concise line and optionally writing XDMF snapshots.
- `cellgen/top/lsm_density.py` implements level-set↔density conversions. Always normalize `phi` to roughly [-1, 1] via `normalize_levelset` before calling `level_set_to_density` or `density_to_level_set`; these expect DG0 density spaces and return a metadata dict (alpha, beta, method, volume_fraction).
- `cellgen/optim/optim_backend_oc.py` wires OC updates. The problem now handles phi↔rho casting and objective assembly; pass `rho_filtered` and `ObjectiveResult` into `OCBackend.update` (element volumes still required for OC updates).
- `cellgen/schedulers/density_lsm_scheduler.py` manages three stages (density → heuristic → level_set). Compare requests use their own interval counter, reset on stage/step-type changes, and currently fire only in the heuristic stage; plateau detection still drives switching, and reinit counters mirror compare resets. `DensityLSMDriver` consumes `should_compare`/`should_reinitialize`, logs stage/method/plateau via the problem, and caches accepted trial FEM results without overwriting objectives mid-compare.
- `cellgen/metrics/` centralizes density/transition metrics (`mnd`, `gsr`, `topology_activity_index`, `oia`); callers import from `cellgen.metrics` instead of `cellgen.top.simp`.

## Problem setup and utilities
- `cellgen/problems/cantilever_beam.initialize_cantilever_problem` builds the 2D quad cantilever mesh, boundary conditions, and cosine-initialized level set (reinitialized via `reinitialize_level_set`); tests use it as the default fixture.
- Utility helpers such as `min_mesh_size`, `normalize_levelset`, and SDF reinitialization are expected before applying filters or conversions; filters operate on DG0 arrays and assume mesh-derived element volumes.

## Docs / build
- Build Sphinx docs from repo root with `PYTHONPATH=. sphinx-build -b html docs/source docs/build` (see README). `requirements.txt` lists only doc deps; runtime requires FEniCSx/dolfinx, mpi4py, pyvista, etc., provisioned separately.

## Tests / visualization
- Tests under `tests/top/` rely on FEniCSx and PyVista; several open interactive windows and MPI-aware meshes. Do not run them unless explicitly requested, and ensure the project root is on `PYTHONPATH` (especially under WSL/conda).
- Scheduler-only coverage lives in `tests/schedulers/`; these are pure-Python and generate beta/stage plots with Matplotlib using the Agg backend.

## Annotations  
- use reStructuredText (RST) for comment and documentation.
- prefer using `r"""\rho"""` + comments and directly use equations, rather than double escape sign`\\rho`
- Keep the original docs for functions and classes, especially the equations should be unchanged after moving some functions, Change it unless I explicitly ask for it.


- cell_region = Region([0.0, 0.0], [1.0, 1.0], dim=2) is the cell’s definition region, and placement into
  another domain should be handled by region mapping/interpolation, not by redefining the cell region.

## Core Project Modules Structure


| Core Modules | What it Implement                                                                                            |
| ------------ | ------------------------------------------------------------------------------------------------------------ |
| `Problems`   | `Filter Operations` , `Objective and sensitivity computation` , and probably `forward_cast`, `backward_cast` |
| `Backends`   | Receive Targets and Gradient Results, implement `Update` method                                              |
| `Scheduler`  | increasing of variable $\beta$,  the `State` control signal, and the `Reinitialization` signals              |
