# DB-LSM

**Density-Bridged Level-Set Method for smooth-boundary topology optimization**

<p align="center">
  <span><a href="https://arxiv.org/abs/2612.07382"><img src="https://img.shields.io/badge/arXiv-2612.07382-b31b1b" alt="arXiv preprint 2612.07382"></a></span>
  <span><a href="#citing-db-lsm"><img src="https://img.shields.io/badge/manuscript-under%20review%20at%20SMO-informational" alt="Manuscript: under review at Structural and Multidisciplinary Optimization"></a></span>
  <span><a href="https://doi.org/10.5281/zenodo.24718198"><img src="https://zenodo.org/badge/github/1120445017.svg" alt="DOI"></a></span>
  <span><a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue" alt="License: AGPL-3.0"></a></span>
  <span><a href="https://github.com/FEniCS/dolfinx"><img src="https://img.shields.io/badge/FEniCSx-0.10-green" alt="FEniCSx 0.10"></a></span>
  <span><a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-%E2%89%A53.10-yellow" alt="Python 3.10+"></a></span>
</p>

A FEniCSx framework that couples the density and level-set fields through a differentiable,
volume-constrained mapping — giving you the global search speed of SIMP with the clean,
additive-manufacturing-friendly boundaries of the level-set method.

---

> [!IMPORTANT]
> This repository is no longer maintained because we are progressing on another work that includes a refactored version of this repository.  Issues here will be solved, but not in this repository.
>
> The new work is currently private and scheduled to be published in Jan. 2027. If you want new functions or have questions, you can ask us on the issue page.
>
> Our manuscript has been submitted to Structural Multidisciplinary Optimization for review.

---

## Contents

- [What is DB-LSM?](#what-is-db-lsm)
- [Highlights](#highlights)
- [Results at a glance](#results-at-a-glance)
- [Repository structure](#repository-structure)
- [Module reference](#module-reference)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Usage tutorial](#usage-tutorial)
  - [Anatomy of a DB-LSM run](#1-anatomy-of-a-db-lsm-run)
  - [Configuring the problem](#2-configuring-the-problem)
  - [Choosing an updating backend](#3-choosing-an-updating-backend)
  - [The three stages and scheduler signals](#4-the-three-stages-and-scheduler-signals)
  - [Reading the outputs](#5-reading-the-outputs)
  - [Visualizing and exporting geometry](#6-visualizing-and-exporting-geometry)
  - [Running the full benchmark matrix](#7-running-the-full-benchmark-matrix)
  - [Advanced recipes](#8-advanced-recipes)
  - [Pitfalls and gotchas](#9-pitfalls-and-gotchas)
- [Performance notes: the linear solver](#performance-notes-the-linear-solver)
- [Building the documentation](#building-the-documentation)
- [Citing DB-LSM](#citing-db-lsm)
- [License and contact](#license-and-contact)

---

## What is DB-LSM?

Density-based topology optimization (SIMP) is fast and explores the design space aggressively, but it
produces gray transition regions, staircase boundaries and checkerboards that need heavy
post-processing. The level-set method (LSM) produces clean, smooth interfaces and handles
topological merging naturally, but it converges slowly, cannot nucleate holes on its own, and reacts
strongly to the initial condition. DB-LSM is built on a simple observation:

> The density field converges to a sound topology even from a *discrete*, level-set-like
> initialization. So the density field can be used as a **carrier** that drives the level-set field.

The bridge is a differentiable, volume-constrained mapping $\mathcal{H}$ from the normalized
level-set function $\phi \in [-1, 1]$ to a density field:

$$
\mathcal{H}(\phi,\alpha,\beta,\gamma) = \alpha\,\frac{1}{1 + \gamma\, e^{-\beta \phi}},
\qquad \gamma = \frac{\alpha}{V_f} - 1,
\qquad V_f + \delta_m \leq \alpha \leq 1
$$

| Symbol | Meaning |
| --- | --- |
| $\alpha$ | Dynamic scale parameter, found by bisection so that $\int_D \mathcal{H}\,\mathrm{d}\Omega = V_f\,\lvert D\rvert$ every iteration |
| $\beta$ | Steepness; continued from $\beta_0 \approx 8$ up to $100$–$150$, turning $\mathcal{H}$ into a Heaviside |
| $\gamma$ | Threshold parameter, fixed by the volume fraction |
| $V_f$ | Prescribed target volume fraction |
| $\delta_m$ | Small exclusion margin keeping the volume w.r.t. $\alpha$ monotone |

Because $\mathcal{H}$ is differentiable and volume-matched, the **objective is always evaluated on the
mapped density**. That single design choice is what lets DB-LSM switch freely between a density-based
update and a Hamilton–Jacobi level-set update during the same optimization, because both schemes
differentiate the *same* objective.

<p align="center">
  <img src="assets/readme/fig_mapping_reference.png" alt="Volume-constrained mapping: (a) direct level-set initialization, (b) mapped density, (c) sensitivity field dH/dphi" width="100%">
  <br>
  <sub><b>Fig. 1</b> — The volume-constraint mapping. (a) density from a direct level-set initialization, (b) mapped density ℋ(φ, α, β, γ) from the normalized level set, (c) the mapping sensitivity ∂ℋ/∂φ, which is concentrated in a narrow band around the interface.</sub>
</p>

<p align="center">
  <img src="assets/readme/fig_mapping_function.png" alt="The density-mapping function H(phi) plotted for alpha = 0.6" width="440">
  <br>
  <sub><b>Fig. 2</b> — The mapping function at α = 0.6. It is Heaviside-like with ℋ(0) = V<sub>f</sub>, so the level-set zero iso-surface is pinned to the target density and the interface does not drift.</sub>
</p>

The second ingredient is **sensitivity transfer**. Given $\partial J/\partial \tilde\rho$ from the
density space, the level set is updated either element-wise,

$$
\Delta\phi_e = \mathcal{B}(\phi_e)\,\frac{\Delta\tilde\rho_e}{\widehat{\partial\mathcal{H}/\partial\phi}\big|_e},
\qquad
\mathcal{B}(\phi) = \frac{4e^{-\beta\phi}}{\left(1+e^{-\beta\phi}\right)^2},
$$

or through the chain rule, $\mathrm{d}J/\mathrm{d}\phi_e = \sum_k \partial J/\partial\tilde\rho_k \cdot
\mathrm{d}\tilde\rho_k/\mathrm{d}\phi_e$, for a general gradient-based solver such as MMA. The
**boundary factor** $\mathcal{B}$ confines the update to a band around the interface, which is what keeps
the density-bridged update stable — and which is also why the element-wise variant cannot nucleate
holes away from the boundary (see [hole nucleation](#8-advanced-recipes)).

Finally, an **adaptive three-stage scheduler** wraps everything:

```
 stage 1: DENSITY      stage 2: HEURISTIC         stage 3: LEVEL_SET
 (density-bridged      (compare DB vs. H-J       (Hamilton–Jacobi
  global exploration)   by OIA, switch freely)    boundary refinement)
```

with plateau detection, $\beta$ continuation and level-set reinitialization running alongside. The
result: you get a smooth, printable structure at *whatever iteration budget you can afford* — no
strict convergence required.

<p align="center">
  <img src="assets/readme/fig_cantilever_convergence.png" alt="Cantilever convergence comparison: DB(OC+elem) and DB(MMA+grad) versus SIMP(OC), SIMP(MMA) and LSM" width="640">
  <br>
  <sub><b>Fig. 3</b> — Cantilever benchmark (100×50 mesh, V<sub>f</sub> = 0.4). Both density-bridged variants reach a lower compliance faster than SIMP and classical LSM, with reinitialization spikes kept bounded.</sub>
</p>

---

## Highlights

- **Fast.** Per-iteration cost is $1.35\%$ above classical SIMP in 3D and **45–62 % below classical LSM**
  on the 2D cantilever benchmark — while producing fundamentally smoother boundaries.
- **Volume-constrained by construction.** The mapping solves for $\alpha$ by bisection every
  iteration, so the *mapped* density satisfies $\int \mathcal{H} = V_f|D|$ without a penalty term.
- **Seamless scheme switching.** Density-bridged and Hamilton–Jacobi updates share one objective, so
  the framework can compare them and switch mid-run using the **objective improvement asymmetry (OIA)**
  metric instead of a fixed schedule.
- **Budget-aware results.** The last stage is a boundary-refinement stage, so you get a usable, smooth
  geometry at almost any iteration cap — see [Fig. 6](#results-at-a-glance).
- **Four methods, one interface.** `DensityLSMOptimProblem` (DB-LSM), `LevelSetOptimProblem` (LSM),
  `ODELSMProblem` (ODE-LSD), and `SIMPOptimProblem` (SIMP) share the same benchmark and output
  conventions, making apples-to-apples comparison trivial.
- **Built for dataset generation.** Clean boundaries, a stable `.npy` best-result format, STL/VTP
  export, and a 2D/3D lattice-connection benchmark suite aimed at generating structural datasets.

---

## Results at a glance

<table>
<tr>
<td width="50%">
<img width="430" src="assets/readme/fig_lbracket.jpg" alt="L-bracket: SIMP vs LSM vs ODE-LSD vs DB-LSM">
<br><sub><b>Fig. 4</b> — L-bracket (100×100, V<sub>f</sub> = 0.4): converged density of SIMP (a) and level sets of classical LSM (b), ODE-LSD (c) and DB-LSM (d). DB-LSM suppresses the unconverged gray region at the re-entrant corner.</sub>
</td>
<td width="50%">
<img width="430" src="assets/readme/fig_alcoa_bracket.jpg" alt="Alcoa aircraft bracket: SIMP, ODE-LSD, DB-LSM with stress and displacement">
<br><sub><b>Fig. 5</b> — Alcoa aircraft bracket (120k hex, V<sub>f</sub> = 0.2): shapes from SIMP (a), ODE-LSD (b), DB-LSM (c), with maximum principal stress (d–f) and displacement (g–i).</sub>
</td>
</tr>
<tr>
<td width="50%">
<img width="450" src="assets/readme/fig_budget.png" alt="DB-LSM results at different maximum iteration budgets">
<br><sub><b>Fig. 6</b> — The same L-bracket solved with iteration budgets from 10 to 100. DB-LSM produces a coherent, smooth design at every budget (SIMP reference at J = 2.7823).</sub>
</td>
<td width="50%">
<img width="450" src="assets/readme/fig_hole_nucleation.jpg" alt="Hole nucleation study on the MBB beam">
<br><sub><b>Fig. 7</b> — MBB beam from a full-solid start (120×40). Topological-derivative hole nucleation rescues the element-wise transfer (c→d, f→g); the gradient-based transfer nucleates holes on its own (e, h).</sub>
</td>
</tr>
<tr>
<td width="50%">
<img width="450" src="assets/readme/fig_lattice_2d.png" alt="2D heterogeneous lattice connection compared with SIMP">
<br><sub><b>Fig. 8</b> — 2D heterogeneous lattice connection at V<sub>f</sub> = 0.2: SIMP design (a) and its patterned connections (c), DB-LSM design (b) with smooth strut-tip connections (d).</sub>
</td>
<td width="50%">
<img width="450" src="assets/readme/fig_lattice_3d.jpg" alt="3D lattice connection results">
<br><sub><b>Fig. 9</b> — 3D lattice connection: initial hole layouts (3×3, 5×5) and the DB-LSM intersections at V<sub>f</sub> = 0.10 and 0.15.</sub>
</td>
</tr>
</table>

<p align="center">
  <img src="assets/readme/fig_lattice_compliance.png" alt="Extracted compliance for several methods across volume constraint settings" width="780">
  <br>
  <sub><b>Fig. 10</b> — Extracted compliance of DB-LSM, SIMP, LSM and ODE-LSD across six target volume fractions on the 2D lattice-connection problem.</sub>
</p>

---

## Repository structure

`cellgen` is the library; everything else exists to drive it, test it, or document it.

```
DB-LSM/
├── cellgen/                    # ★ the library — FEniCSx topology optimization
│   ├── problems/               #   optimization problems: DB-LSM, LSM, ODE-LSM, SIMP
│   ├── drivers/                #   DensityLSMDriver: stage loop, OIA comparison, nucleation
│   ├── schedulers/             #   three-stage scheduler + plateau detector (pure Python)
│   ├── backend/                #   optimizer backends: OC, MMA, MMA-bridged, LSM, ODE-LSM
│   ├── filters/                #   Helmholtz, distance, tanh projection, threshold projection, Allen–Cahn
│   ├── top/                    #   math core: level-set↔density casting, velocity extension, H-J update
│   ├── sdf/                    #   reinitialization, normalization, SDF blending
│   ├── optim/                  #   OC / MMA numerics, OptimizationHistory (pure NumPy)
│   ├── metrics/                #   mnd, gsr, TAI, OIA
│   ├── materials/              #   MaterialProperty, StructuralSteel
│   ├── mechanics.py            #   strain/stress/UFL forms, SIMP interpolation
│   ├── interfaces/             #   Protocol contracts between layers
│   ├── utils/                  #   meshes, volumes, Heaviside/Dirac, LU solvers, L2 projection, H¹
│   ├── io/                     #   STL / VTP / VTU export, mesh→SDF
│   ├── plot/                   #   contour + PyVista visualization
│   ├── postprocessing/         #   consistent-density compliance, floating-island removal
│   ├── benchmarks/             #   problem initializers (geometry, BCs, φ₀, masks)
│   ├── cells/                  #   strut/TPMS unit cells, meshing, lattice database
│   └── homo/                   #   numerical homogenization + visualization (needs dolfinx_mpc)
│
├── demos/                      # ★ problem definitions per benchmark — 10 families
│   ├── cantilever_beam/        #   2D cantilever (DB-LSM / LSM / ODE-LSM / SIMP)
│   ├── catilever_bridged_test/ #   bottom-loaded cantilever — standalone runnable
│   ├── cantilever_3d/          #   3D cantilever
│   ├── mbb_beam/               #   half MBB beam
│   ├── L_bracket/              #   L-bracket
│   ├── square_2d/              #   quarter square under biaxial tension — standalone runnable
│   ├── gripper/                #   2D compliant gripper (custom objective: displacement maximization)
│   ├── cell_conn/              #   2D/3D heterogeneous lattice connection
│   ├── plate_support_3d/       #   3D plate support
│   └── alcoa_aerocraft_bracket/ #  3D Alcoa aircraft bracket (engineering case)
│
├── archives/                   # ⚠ reference only: historical run scripts + saved results.
│   │                           #   Contains the `sol_*.py` runners that actually execute most demos,
│   │                           #   plus the CSV/NPY results quoted in the manuscript. DO NOT MODIFY.
│   ├── Cantilever_example/     #   2D cantilever: DB-LSM(OC/MMA), LSM, ODE-LSM, SIMP, comparisons
│   ├── Cantilever_3d_example/  #   3D cantilever runs
│   ├── L_bracket_example/      #   L-bracket: all methods, different filter radii
│   ├── MBB_example/            #   MBB beam runs
│   ├── Alcoa_bracket_3d_example/
│   ├── plate_support_3d/
│   ├── gripper_2d/
│   ├── single_cell_conn_2d/    #   lattice connection, 2D
│   ├── single_cell_conn_3d/    #   lattice connection, 3D (3×3, 5×5)
│   └── cell_dataset_generation_2d/  # dataset generation scripts
│
├── tests/                      # test & validation scripts (need FEniCSx + PyVista)
│   ├── top/                    #   casting, ground structure, Allen–Cahn, SIMP utils
│   ├── schedulers/             #   pure-Python scheduler tests (safe to run anywhere)
│   ├── filters/  sdf/  utils/  io/  mechanics/  homo/  optim/  benchmarks/ ...
│   └── README.md
│
├── docs/                       # Sphinx documentation
│   ├── source/                 #   RST API stubs + conf.py
│   ├── proofs/OC_Asymptotic_Proof.pdf   # derivation behind the OC asymptotic update
│   └── Makefile, make.bat
│
├── works/                      # scratch / exploratory scripts
│   ├── scripts/mapping_function.py       # standalone plot of the mapping H(φ)
│   ├── scripts/illustration_of_init_cond.py
│   ├── mbb_beam_examples/DBLSM/more_holes.py
│   └── slepc_test.py                     # SLEPc eigensolver smoke test (not TO)
│
├── reports/                    # slide deck + figure dump for internal reports
├── backup/                     # legacy code kept for reference (not imported anywhere)
│
├── assets/readme/              # down-sampled figures used by this README
├── AGENTS.md                   # contributor/agent orientation notes
├── CITATION.cff                # machine-readable citation metadata
├── TRUSS_Documentation.md      # legacy note on generateTRUSS (see backup/, not wired up)
├── requirements.txt            # documentation tooling + optional third-party libs
└── README.md
```

### How the layers fit together

<p align="center">
  <img src="assets/readme/fig_architecture.png" alt="Full code architecture: Problem, Driver, Backend, Scheduler, and the three update schemes" width="620">
  <br>
  <sub><b>Fig. 11</b> — Code architecture of the framework. Dashed = element-wise transfer, dotted = gradient-based transfer, dash-dot = LSM (Hamilton–Jacobi) update. The <code>Problem</code> owns the physics and the objective, the <code>Backend</code> owns the design-space update, the <code>Scheduler</code> owns the stage transitions, the &beta; schedule, plateau detection and the reinitialize/compare/stop signals, and the <code>Driver</code> coordinates all of them.</sub>
</p>

The dependency direction is strictly bottom-up, which is what keeps the pieces testable:

| Layer | Packages | Responsibility |
| --- | --- | --- |
| **L0 — foundations** | `utils`, `materials`, `mechanics`, `interfaces`, `metrics`, `optim`, `sdf` | Mesh measures, Heaviside/Dirac kernels, linear solvers, material model, UFL forms, quality metrics, pure-NumPy optimizers, level-set reinitialization |
| **L1 — kernels** | `top`, `filters` | The density bridge (`level_set_to_density`), velocity extension, H-J update, and all spatial regularization |
| **L2 — backends** | `backend` | Turn an `ObjectiveResult` into a new design field: OC, MMA, MMA-bridged (level-set space), LSM, ODE-LSM |
| **L3 — orchestration** | `schedulers`, `drivers`, `problems` | Stage/beta/plateau logic, the DB-LSM loop and OIA comparison, and the physics-owning problem classes |
| **L4 — setup & output** | `benchmarks`, `cells`, `homo`, `io`, `plot`, `postprocessing`, `demos` | Problem initialization, unit-cell geometry, homogenization, export and visualization |

A run therefore flows: `benchmarks.initialize_*` → `problems.*OptimProblem` → `problem.solve()` →
`drivers.DensityLSMDriver.run()` → `top.level_set_to_density` → `backend.*.update()` →
`schedulers.DensityLSMScheduler.step()` → `optim.OptimizationHistory` + XDMF snapshots.

---

## Module reference

Every public name listed below is importable from the package or submodule shown.

### Core — the DB-LSM machinery

#### `cellgen.problems` — physics, objective, and the solve loop

The four problem classes. They own the FEM state solve, the filters, metric logging and file output;
subclasses only implement `compute_displacement(mu, lmbda)`.

| Class | File | What it does |
| --- | --- | --- |
| `DensityLSMOptimProblem` + `DensityLSMProblemConfig` | `problems/density_levelset_problem.py` | **DB-LSM.** Owns `forward_cast` (φ→ρ), `optim_target` (filter → FEM → $J$, $\partial J/\partial\rho$, shape sensitivity), `update_level_set`, `log_epoch`, and the whole XDMF/history/best-result pipeline. `solve()` builds a `DensityLSMDriver` and runs it. |
| `LevelSetOptimProblem` + `LevelSetProblemConfig` | `problems/level_set_problem.py` | Classical LSM baseline: shape sensitivity $\beta_J = -\sigma:\varepsilon$, sensitivity filter, H-J advection, Helmholtz/Allen–Cahn, periodic reinitialization, $\Gamma<\text{tol}$ convergence test. |
| `ODELSMProblem` + `ODELSMProblemConfig` | `problems/odelsm_problem.py` | ODE-driven level-set density method (ODE-LSD) baseline: $\phi^{k+1} = \phi^k + \Delta t(\beta - \lambda)$ with a volume-constrained bisection on $\lambda$. |
| `SIMPOptimProblem` + `SIMPOptimProblemConfig` | `problems/simp_problem.py` | Classical SIMP baseline with OC or MMA and optional projection filter. |

`DensityLSMBestResult` (`J`, `phi`, `rho`, `mnd`, `solid_frac`, `target_vol_frac`, `step_type`,
`iter_num`) is the sample snapshot written by `store_best_result`.

#### `cellgen.drivers` — the orchestration loop

| Item | What it does |
| --- | --- |
| `DensityLSMDriver` | The central coordinator. `run()` iterates: reinitialize (if signalled) → `forward_cast` → `optim_target` → update via the selected scheme → `scheduler.step()` → `log_epoch()`. Handles `should_reinitialize`, `should_compare`, `should_stop`. |
| `DensityLSMDriverConfig` | Frozen dataclass for loop-level knobs: `oia_switch_tolerance=-0.02`, `compare_min_interval=5`, `use_early_stop=False`, and the hole-nucleation block (`hole_nucleation`, `nucleation_phi_lim=0.98`, `nucleation_depth=-0.15`, `nucleation_factor=1.3`, `nucleation_top_frac=0.02`, `nucleation_interval=5`, …). |
| `DensityLSMProblemProtocol`, `DensityLSMConfigProtocol` | `typing.Protocol` contracts — the driver never imports `problems`, which keeps the dependency graph acyclic. |
| `DensityLSMOptimTargetResult` | NamedTuple `(rho_filtered, J, dJ_drho, beta)` returned by `optim_target`. |

#### `cellgen.schedulers` — stage control, β continuation, plateau detection

| Item | What it does |
| --- | --- |
| `DensityLSMScheduler` | `step(step_type, objective)` returns a `SchedulerDecision(stage, plateau, mean_relative_change, objective_cv, should_reinitialize, should_compare, should_stop)`. |
| `SchedulerStage` | `DENSITY` → `HEURISTIC` → `LEVEL_SET`, split by `density_iteration_prop` / `heuristic_prop` (defaults 30 % / 35 %). |
| `DensityLSMSchedulerConfig` | `max_iterations`, `use_HJ_steps`, `*_reinit_interval`, `compare_interval`, both stage proportions, plateau thresholds, β schedule (`beta_init`, `beta_second`, `beta_max`), `force_switch_threshold`, `stop_plateau_count`. |
| `PlateauDetector` | Sliding-window stagnation test: plateau when $\mu_J^{(L)} \le \hat\mu$ **and** $\mathrm{CV}^{(L)} < \widehat{\mathrm{CV}}$. |

#### `cellgen.backend` — design-space updates

| Class | Design field | Sensitivity transfer | Notes |
| --- | --- | --- | --- |
| `OCBackend` | $\rho$ (element) | element-wise | `OCBackendConfig`; updates $\rho\sqrt{\max(-\partial J/\partial\rho/\Lambda, \epsilon)}$ with move limit $\zeta$; $\Lambda$ from `optim.optimization_criteria` |
| `MMADensityBackend` | $\rho$ | element-wise | MMA in density space with a volume constraint |
| `MMABridgedBackend` | $\phi$ | gradient-based | MMA in the level-set space ($x \in [-1,1]$); the recommended default (`backend_type="mma-bridged"`) |
| `LSMBackend` | $\phi$ (nodal) | shape sensitivity $\beta_J$ | Pre-compiled Hamilton–Jacobi advection $+\ \omega g$; `use_hilbertian_extension=True` by default |
| `ODELSMBackend` | $\phi$ (nodal) | $-\partial J/\partial\rho$ | $\phi^{k+1}=\phi^k+\Delta t(\beta-\lambda)$, $\lambda$ by bisection |

`ObjectiveResult(value, gradient)` is the common currency, and the `OptimBackend` Protocol declares
`backend_type ∈ {density, density_bridged, level_set}` and `solver_type ∈ {ndarray, Function}`.

#### `cellgen.top` — the mathematical core

| Function | What it does |
| --- | --- |
| `level_set_to_density(phi, V_rho, vol_frac, rho_min, rho_max, beta, tol, elem_mask)` | The bridge. Interpolates φ to DG0, **bisects for α** so that $\int\mathcal{H} = V_f\lvert D\rvert$, returns `ForwardCastResult(rho, drho_dphi, meta)` with `meta = {alpha, beta, method, volume_fraction_phi}`. |
| `rho_from_phi` / `rho_from_phi_drv` | The mapping $\mathcal{H}$ alone / with $\partial\mathcal{H}/\partial\phi$ (φ clipped to a safe band to avoid vanishing gradients). |
| `phi_from_rho` | Inverse mapping — used only to derive bounds. |
| `density_to_level_set` | Inverse cast. **Deprecated**; DB-LSM never maps density back. |
| `compute_velocity_field(...)` | Normal velocity from the shape sensitivity, with the volume-correction Lagrange multiplier and either the Hilbertian extension (default) or a mass-matrix solve. |
| `update_level_set(phi0, V_n, w, g, dt)` | Hamilton–Jacobi update $\partial_t\phi + V_n\lvert\nabla\phi\rvert = \omega g$. |
| `solve_hilbertian_velocity(...)` | $H^1$ velocity extension of De Gournay — adds two derivatives of regularity and avoids spurious void features. |
| `create_ground_structure` / `create_connection_level` | Ground-structure node-pair generation for lattice connections. |

#### `cellgen.filters` — regularization

| Class / function | What it does |
| --- | --- |
| `HelmholtzFilter` | Implicit density filter: $-\alpha^2 h_{\min}^2 \Delta\tilde\rho + \tilde\rho = \rho$ with natural BC |
| `DistanceBasedFilter` | Cone filter $w_{ij} = ((r - d_{ij})/r)^p$; `filter_type="element"` (volume-weighted, DG0) or `"node"` (CG1, no volume weight) |
| `ThresholdProjectionFilter` | The **TPF** from the paper: $\mathcal{F}(s) = \frac{\eta_t\varsigma(\cdot)}{1-\eta_t+(2\eta_t-1)\varsigma(\cdot)}$ with $\varsigma$ a sigmoid. Passes through $(\eta_t,\eta_t)$, so set `eta = vol_frac` to keep the zero iso-surface intact. |
| `ProjectionFilter` / `tanh_projection` | Standard tanh projection, $\eta=0.5$ — shifts the interface when $\eta \ne 0.5$, which is exactly why the TPF exists |
| `AllenCahnFilter` | Phase-field sharpening $\partial_t\phi = \varepsilon^2\Delta\phi - (\phi^3-\phi)$; diffuses features below $\alpha_{AC}h_{\min}$ and pushes $\phi\to\pm1$ |

#### `cellgen.sdf` — level-set hygiene

`normalize_levelset(phi, h_min, factor, nodal_mask)` (reinitialize then clip into $[-1,1]$),
`reinitialize_level_set`, `reinitialize_sdf` (fast marching, structured meshes only), `blend_sdf`,
`dof_array_to_grid`, `compute_max_deviation`, `compute_gradient_variance`.

> Always normalize φ before calling `level_set_to_density` / `density_to_level_set`.

---

### Support — numerics and data

| Package / module | Key API | Purpose |
| --- | --- | --- |
| `cellgen.mechanics` | `strain`, `stress_u`, `stress_e`, `strain_energy`, `strain_energy_density`, `mises_stress`, `mises_strain`, `effective_stress_u/e`, `lame_params`, `effective_lame_params` | UFL constitutive helpers. **Signature convention is `(mu, lmbda)`** — shear modulus first. |
| `cellgen.materials` | `MaterialProperty`, `StructuralSteel` | Isotropic linear elasticity. Supply any consistent pair among `(E,ν)`, `(λ,μ)`, `(E,μ)`, `(λ,ν)`, `(μ,ν)`, `(E,λ)` — the rest are derived and consistency-checked. Also `elasticity_tensor_viogt`, `elasticity_tensor_c4`. |
| `cellgen.interfaces` | `DensityDisplacementInterface` | Protocol requiring `mat`, `msh`, `design_mask`, `compute_displacement(mu, lmbda)`. |
| `cellgen.metrics` | `mnd`, `gsr`, `topology_activity_index`, `oia` | Mean non-discreteness $\overline{4\bar\rho(1-\bar\rho)}$, gray-scale ratio, interface-area activity, and the objective improvement asymmetry that drives scheme switching. |
| `cellgen.optim` | `optimization_criteria`, `monotone_bisection_search_phi`, `MMASolver`, `MMAConfig`, `OptimizationHistory` | OC Lagrange multiplier search (asymptotic or bisection), MMA subproblem wrapper (`mmapy`), and the per-iteration history container. |
| `cellgen.utils` | `Region`, `transform_region_points`, `element_volumes`, `nodal_volumes`, `element_centroids`, `min_mesh_size`, `volume_fraction_phi`, `node_mask_from_elem_mask`, `is_dg0_space`, `is_cg1_space`, `heaviside*`, `dirac_delta*`, `smoothed_sign_function`, `sigmoid`, `solve_linear_problem`, `LinearSolver`, `solve_l2_projection`, `CachedL2Projector`, `Hilbertian_product`, `Hilbertian_norm`, `finite_difference`, `scale_mesh*` | The true base layer: mesh measures, smoothed Heaviside/Dirac kernels, linear solvers, L2 projection, $H^1$ inner products, region algebra. |

---

### Output and analysis

| Package | Key API | Purpose |
| --- | --- | --- |
| `cellgen.io` | `export_stl`, `export_level_set_surface`, `extract_level_set_surface`, `export_function_mesh`, `load_mesh_from_file`, `sdf_grid_from_mesh` | Iso-surface extraction (native contour or marching cubes with a padded exterior so the surface closes at the domain boundary) → `.stl` / `.vtp` / `.ply` / `.obj`; fields → `.vtu`; triangle mesh → SDF volume. |
| `cellgen.plot` | `save_levelset_contour_2d`, `save_threshold_contour_2d`, `plot_function_pv`, `ImplicitPlotter` | Headless PNG writers (Matplotlib `Agg`) and interactive PyVista views. |
| `cellgen.postprocessing` | `consist_density`, `final_structural_strain_energy` | Re-filter and re-project a density field so compliance is reported on a consistent field — use this when comparing methods fairly. |

---

### Setup, lattice cells, homogenization

| Package | Key API | Purpose |
| --- | --- | --- |
| `cellgen.benchmarks` | `initialize_cantilever_example_mid`, `initialize_cantilever_example_bottom`, `initialize_cantilever_3d`, `initialize_mbb_beam_example`, `initialize_L_bracket`, `initialize_square_problem_2d`, `initialize_gripper_2d`, `initialize_plate_support_3d`, `initialize_alcoa_bracket_3d`, `initialize_cell_conn_2d/3d`, `initialize_holes` | Build mesh, material, spaces `V1` (CG1 level set) / `V2` (displacement), initial φ₀, Dirichlet BCs, tagged load measure(s) and design masks. Returning `(mat, msh, V1, V2, phi0, bcs, ds_load)` is the common contract. |
| `cellgen.cells` | `StrutCell`, `TPMSCell`, `BaseCell`, `build_strut_levelset`, `build_cell_density`, `StrutLatticeDatabase` | Strut/TPMS unit-cell geometry: point+connectivity definitions, capsule-SDF sampling, periodic gmsh meshing, and a picklable lattice database (`STRUT_SPECS_2D`, `STRUT_SPECS_3D`). |
| `cellgen.homo` | `CellHomogenization`, `HomogenizationVisualizer` | Periodic homogenization of a unit cell → effective elasticity tensor $\mathbb{C}^H$, plus directional Young's-modulus / anisotropy reports. **Requires the optional `dolfinx_mpc`.** |

> `cellgen.homo` and the `cell_conn` benchmarks need `dolfinx_mpc`. `cellgen/__init__.py` guards that
> import and prints `dolfinx_mpc is unavailable, cell connection benchmark would be unaccessable`
> instead of failing.

### `demos/` — one folder per benchmark

Each folder defines a `Problem` subclass per method. **Only 5 files are directly runnable** — the rest
are library modules, executed by the `sol_*.py` runners in `archives/`.

| Folder | Benchmark | Runnable directly? |
| --- | --- | --- |
| `square_2d/` | Quarter square, biaxial tension, $100\times100$ | ✅ `square_2d_DBLSM.py` (runs both `oc` and `mma-bridged`), `square_2d_SIMP.py` |
| `catilever_bridged_test/` | Bottom-loaded 2D cantilever, $100\times70$ | ✅ `cantilever_btm_DBLSM.py`, `cantilever_btm_SIMP.py` |
| `mbb_beam/` | Half MBB beam, $120\times40$ | ✅ `mbb_beam_SIMP.py` (DB-LSM via `archives/MBB_example/`) |
| `cantilever_beam/` | 1.0 × 0.5 cantilever, $100\times50$, 6×4 holes | via `archives/Cantilever_example/*/sol_*.py` |
| `cantilever_3d/` | 3D cantilever, $80\times40\times25$ | via `archives/Cantilever_3d_example/*/sol_*.py` |
| `L_bracket/` | L-bracket, $100\times100$, 5×5 holes | via `archives/L_bracket_example/*/sol_*.py` |
| `gripper/` | 2D compliant gripper (displacement maximization) | via `archives/gripper_2d/gripper_simp/sol_*.py` |
| `cell_conn/` | 2D/3D lattice connection (periodic BCs) | via `archives/single_cell_conn_2d/` and `_3d/` |
| `plate_support_3d/` | 3D plate support, $60\times60\times25$ | via `archives/plate_support_3d/sol_*.py` |
| `alcoa_aerocraft_bracket/` | 3D Alcoa bracket, 120k hex | via `archives/Alcoa_bracket_3d_example/` |

---

## Installation

DB-LSM is **not** a pip-installable package — it is a source tree that expects FEniCSx and its
neighbours to be provisioned in the environment (typically conda, often under WSL).

### 1. FEniCSx

Install **FEniCSx 0.10** (the version used for all timings in the manuscript) via conda-forge:

```bash
conda create -n dblsm -c conda-forge fenics-dolfinx=0.10 mpich pyvista matplotlib scipy tqdm
conda activate dblsm
```

### 2. Python libraries

```bash
# Lattice-cell meshing, SDF, export, homogenization visualization
conda install -c conda-forge gmsh python-gmsh meshio trimesh scikit-fmm scikit-image seaborn sympy
pip install mesh_to_sdf mmapy pyinstrument
```

`requirements.txt` only lists the **documentation** toolchain plus a few optional libraries. It is not
a complete runtime manifest.

### 3. Optional extras

| Library | Needed for |
| --- | --- |
| `dolfinx_mpc` | `cellgen.homo`, `cellgen.benchmarks.cell_conn_2d/3d`, all of `demos/cell_conn/` |
| `slepc4py` | only `works/slepc_test.py` (eigen-solver demo, unrelated to topology optimization) |
| `mmapy` | the MMA backends (`mma`, `mma-bridged`) |
| `mesh_to_sdf`, `trimesh` | `cellgen.io.tri_mesh_sdf` |

### 4. Put the repo on `PYTHONPATH`

There is no `setup.py` / `pyproject.toml`; `cellgen` is imported from the source tree. The repo ships a
`.env` for VS Code (`PYTHONPATH=${PYTHONPATH}:.`, `OMP_NUM_THREADS=4`), and `.vscode/tasks.json`
provides a 4-rank MPI task. From a shell:

```bash
cd /path/to/DB-LSM
export PYTHONPATH=.
```

> Under WSL/conda always export `PYTHONPATH` to the project root, otherwise `import cellgen` fails.

---

## Quick start

The fastest honest smoke test is the quarter-square benchmark, which runs both density backends:

```bash
cd /path/to/DB-LSM
export PYTHONPATH=.
python demos/square_2d/square_2d_DBLSM.py
```

It chdirs into its own folder, so the outputs land next to the script:

```
demos/square_2d/
├── square_2d_dbslm_oc_results/
│   ├── square_2d_dbslm_oc.xdmf           # per-iteration rho, phi, elem_mask
│   └── square_2d_dbslm_oc_history.csv    # one row per iteration
└── square_2d_dbslm_mma_bridged_results/
    ├── square_2d_dbslm_mma_bridged.xdmf
    └── square_2d_dbslm_mma_bridged_history.csv
```

Two more standalone scripts: `demos/mbb_beam/mbb_beam_SIMP.py` (SIMP baseline) and
`demos/catilever_bridged_test/cantilever_btm_DBLSM.py` (bottom-loaded cantilever, DB-LSM).

Open the `.xdmf` in ParaView to watch ρ and φ evolve. To run anything 3D, use MPI (the 3D demos are
library modules, so drive them through their archived runners):

```bash
mpirun -n 4 bash -c "PYTHONPATH=. python archives/plate_support_3d/sol_plate3d_DBLSM_oc.py"
```

---

## Usage tutorial

### 1. Anatomy of a DB-LSM run

Every DB-LSM script is four steps: **initialize a benchmark → subclass the problem → build a config →
call `solve()`**.

```python
from dolfinx import fem
import ufl

from cellgen.problems import DensityLSMOptimProblem, DensityLSMProblemConfig
from cellgen.drivers import DensityLSMDriverConfig
from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.mechanics import strain, stress_e
from cellgen.utils import LinearSolver


# ---- 1. Problem definition -------------------------------------------------
class MyCantilever(DensityLSMOptimProblem):
    """Only compute_displacement is mandatory."""

    def __init__(self, config: DensityLSMProblemConfig):
        mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example_mid(
            L=1.0, H=0.5, elx=100, ely=50, hole_x=6, hole_y=4
        )
        V0 = fem.functionspace(msh, ("DG", 0))          # density space
        super().__init__(mat=mat, msh=msh, V0=V0, V1=V1, phi0=phi0, config=config)

        self.V2, self.bcs, self.ds_load = V2, bcs, ds_load
        self.traction = fem.Constant(msh, (0.0, -1.5e6))

        # cache the assembly/factorization of the stiffness operator
        self._mu, self._lmbda = fem.Function(V0), fem.Function(V0)
        u, v = ufl.TrialFunction(V2), ufl.TestFunction(V2)
        a = ufl.inner(
            stress_e(self._mu, self._lmbda, strain(u)), strain(v)
        ) * ufl.dx
        L = ufl.inner(self.traction, v) * self.ds_load
        self._solver = LinearSolver(comm=msh.comm, a=a, bcs=bcs)
        self.L_form = fem.form(L)
        self.u_sol = fem.Function(V2)

    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        self._mu.x.array[:] = mu.x.array[:]
        self._lmbda.x.array[:] = lmbda.x.array[:]
        self._solver.solve(L_form=self.L_form, u=self.u_sol)
        return self.u_sol


# ---- 2. Configuration ------------------------------------------------------
cfg = DensityLSMProblemConfig(
    vol_frac=0.4,
    max_iterations=100,
    backend_type="mma-bridged",   # density-bridged + gradient transfer
    result_dir="my_run/",
    history_filename="history.csv",
)

# ---- 3. Solve --------------------------------------------------------------
problem = MyCantilever(cfg)
phi = problem.solve(driver_config=DensityLSMDriverConfig())
```

`problem.solve()` internally creates the `DensityLSMDriver`, opens the XDMF file, runs the staged
loop, writes `history.csv`, and (optionally) stores the best result.

Two extension points you will occasionally override beyond `compute_displacement`:

- **`optim_target(rho, return_sens=True)`** — return a custom objective and gradient (see the gripper,
  which maximizes output displacement instead of minimizing compliance:
  `demos/gripper/gripper_dblsm.py`).
- **`initialize_density()`** — only relevant for the SIMP problem; used by the Alcoa, cell-connection
  and plate-support demos to respect a design mask.

<p align="center">
  <img src="assets/readme/fig_cantilever_setup.png" alt="Cantilever benchmark geometry: 2.0 x 1.0 domain, 100 x 50 mesh, fixed left edge, traction at mid-right" width="560">
  <br>
  <sub><b>Fig. 12</b> — The cantilever benchmark shown in the paper: a 2.0 m × 1.0 m domain on a 100×50 mesh, fixed at the left edge, with traction τ = 1.5×10<sup>6</sup> N/m applied at mid-height on the right edge. The code example above uses the half-scale geometry (<code>L=1.0</code>, <code>H=0.5</code>), which is dimensionally equivalent.</sub>
</p>


---

### 2. Configuring the problem

`DensityLSMProblemConfig` is the single knob panel. Grouped by concern:

**Physics and volume**

| Field | Default | Notes |
| --- | --- | --- |
| `vol_frac` | *(required)* | Target $V_f$. Also sets the TPF threshold `eta` and the mapping's $\gamma$. |
| `penalty` | `3.0` | SIMP exponent $p$ in $E_{\text{eff}} = E(\rho_{\min} + (1-\rho_{\min})\rho^p)$ |
| `rho_min` / `rho_max` | `1e-3` / `1.0` | Weaker material bound / physical density cap |

**Filters and regularization**

| Field | Default | Notes |
| --- | --- | --- |
| `apply_density_filter`, `density_filter_radius` | `True`, `1.5` | Cone filter on ρ, radius in units of $h_{\min}$ |
| `apply_proj_filter`, `proj_filter_beta` | `True`, `5.0` | Threshold projection; **keep β small**, large values create spurious holes |
| `apply_sensitivity_filter`, `sensitivity_filter_radius`, `sensitivity_filter_p` | `True`, `2.0`, `1.25` | Node filter on the shape sensitivity for the H-J stage |
| `apply_helmholtz_filter`, `helmholtz_filter_alpha` | `False`, `0.1` | Off by default — see [pitfalls](#9-pitfalls-and-gotchas) |
| `apply_allen_chain_filter`, `allen_chain_filter_*` | `True`, `0.6 / 1.0 / 0.1 / 1` | Phase-field sharpening, H-J stage only |
| `norm_factor` | `5.0` | $\kappa$ in $\phi = \mathrm{clamp}(-\text{SDF}/(\kappa h_{\min}))$; smaller keeps finer features |
| `strict_boundary_mask` | `False` | Fix φ at boundary-adjacent dofs |

**Scheduler and stage control** (mirrors `DensityLSMSchedulerConfig`)

| Field | Default | Notes |
| --- | --- | --- |
| `max_iterations` | `100` | Total budget — this is your "iteration budget" knob |
| `use_HJ_steps` | `True` | `False` ⇒ pure density-bridged updates with a linear β ramp, no stage switching |
| `density_iteration_prop` / `heuristic_prop` | `0.30` / `0.35` | Stage 1 / stage 2 shares; stage 3 gets the rest |
| `density_reinit_interval` / `level_set_reinit_interval` | `10` / `3` | Reinit cadence per active scheme |
| `beta_init` / `beta_second` / `beta_max` | `8` / `100` / `100` | β continuation endpoints |
| `plateau_window`, `plateau_mean_threshold`, `plateau_cv_threshold` | `10`, `5e-3`, `0.10` | Stagnation test |
| `force_switch_threshold` | `0.90` | Force the switch to the level-set stage at this fraction of the budget |

**Density backend**

| Field | Default | Notes |
| --- | --- | --- |
| `backend_type` | `"mma-bridged"` | `"oc"` \| `"mma"` \| `"mma-bridged"` |
| `mma_asyinit`, `mma_asydecr`, `mma_move` | `0.5`, `0.7`, `0.1` | MMA asymptotes and move limit |
| `mma_auxiliary_penalty`, `mma_auxiliary_penalty_sq`, `mma_log_constraint` | `1e6`, `1.0`, `False` | Auxiliary penalty controls how fast the solid fraction relaxes to $V_f$ |

**Level-set backend**

| Field | Default | Notes |
| --- | --- | --- |
| `lsm_backend_type` | `"lsm"` | `"lsm"` (Hamilton–Jacobi) or `"odelsm"` |
| `mu_lsm` | `0.1` | $H^1$ regularization scale in the velocity extension |
| `use_hilbertian_extension` | `True` | Hilbertian velocity extension (recommended) |
| `velocity_factor`, `volume_penalty` | `1.0`, `10.0` | H-J time step scale and volume-correction weight |

**Output**

| Field | Default | Notes |
| --- | --- | --- |
| `result_dir` | `"density_lsm_optim_results/"` | **Relative to the process CWD**, not the script |
| `result_filename` | `"density_lsm_optim.xdmf"` | Per-iteration `rho`, `phi`, `elem_mask` (+ `displacement` if enabled) |
| `history_filename` | `"history.csv"` | One row per iteration |
| `store_best_result`, `best_sample_vf_tol`, `best_result_filename` | `False`, `0.025`, `"dblsm_best_result.npy"` | Sample the best level-set-stage state within a volume tolerance |
| `save_best_result_plot`, `write_displacement`, `compute_consist_compliance` | `False` | Serial-only plots, displacement snapshots, consistent-compliance column |

Loop-level behaviour lives in a **separate** object, `DensityLSMDriverConfig`, passed to `solve()`:

```python
from cellgen.drivers import DensityLSMDriverConfig

problem.solve(driver_config=DensityLSMDriverConfig(
    oia_switch_tolerance=-0.02,   # switch when OIA drops below this
    compare_min_interval=5,       # at least N steps between trial comparisons
    use_early_stop=False,         # stop when the scheduler says so
    hole_nucleation=False,        # topological-derivative nucleation (element transfer only)
))
```

---

### 3. Choosing an updating backend

| `backend_type` | Solver | Sensitivity transfer | When to use |
| --- | --- | --- | --- |
| `"oc"` | Optimality criteria | element-wise ($\Delta\rho \to \Delta\phi$ via $\partial\mathcal{H}/\partial\phi$, boundary factor) | Cheapest. The L-bracket and 2D lattice-connection results use this. No interior hole nucleation — pair with `hole_nucleation=True` or a good initial hole layout. |
| `"mma"` | MMA, density space | element-wise | MMA convergence control but still element transfer. |
| `"mma-bridged"` | MMA, level-set space | gradient-based ($\mathrm{d}J/\mathrm{d}\phi$ by chain rule) | **Recommended default.** Robust, and the gradient transfer preserves intrinsic hole nucleation once gradient clipping is applied. All 3D cases use this. |

`lsm_backend_type` picks what runs in the final refinement stage: `"lsm"` (Hamilton–Jacobi, default) or
`"odelsm"` (reuses the ODE-LSD update inside the DB-LSM loop).

Rule of thumb from the manuscript: use **OC + element transfer for 2D problems with a reasonable
initial hole layout**, and **MMA + gradient transfer for 3D or hard problems** where the initial
condition is poor.

---

### 4. The three stages and scheduler signals

The scheduler divides `max_iterations` into three stages and emits a `SchedulerDecision` each step:

| Stage | Iterations | Active scheme | What happens |
| --- | --- | --- | --- |
| 1 — `DENSITY` | first `density_iteration_prop` | always density-bridged | Global exploration at fixed `beta_init`. Hole nucleation is allowed here if enabled. |
| 2 — `HEURISTIC` | next `heuristic_prop` | compares DB vs. H-J | β is ramped linearly toward `beta_second`. On a plateau (or every `compare_interval`), a trial step of the *inactive* scheme is evaluated and OIA decides whether to switch. |
| 3 — `LEVEL_SET` | remainder | always H-J | Boundary refinement at high β; Allen–Cahn sharpening active. Committed permanently once entered (on plateau, or forced at `force_switch_threshold`). |

Early stopping is available via `stop_plateau_count` consecutive plateaus, but it is **off by default**
(`use_early_stop=False`) — deliberately, because the framework is designed to produce good geometry at
*any* budget rather than to run to convergence.

Signals you can rely on in logs: `stage`, `method` (`density` / `level_set`), `plateau`, `beta`,
`mean_rc` (mean relative objective change), `cv` (objective coefficient of variation).

---

### 5. Reading the outputs

**`history.csv`** — one row per iteration. Column names:

```
iteration, convergence, volume_fraction, strain_energy, vol_frac_change, mnd,
avg_material_move, beta, target_gradient, gsr, interface_area, tai,
plateau, mean_rc, cv, delta_t, solid_frac, method
```

| Column | Meaning |
| --- | --- |
| `strain_energy` | The objective $J$ (compliance) evaluated on the mapped density |
| `volume_fraction` | Mean mapped density over the design mask |
| `solid_frac` | True solid fraction of the level set, $\lvert\{\phi>0\}\rvert/\lvert D\rvert$ — **this** should track `vol_frac` |
| `mnd` | Mean non-discreteness, $\overline{4\bar\rho(1-\bar\rho)}$: 0 = black/white, 1 = fully gray |
| `gsr` | Gray-scale ratio: fraction of elements strictly between void and solid |
| `beta` | Current mapping steepness |
| `plateau`, `mean_rc`, `cv` | Plateau flag and the two statistics behind it |
| `delta_t` | Wall-clock seconds for the iteration |
| `method` | `density` or `level_set` — which scheme produced this step |

Quick-check with pandas:

```python
import pandas as pd

h = pd.read_csv("demos/square_2d/square_2d_dbslm_oc_results/square_2d_dbslm_oc_history.csv")
print(h[["iteration", "method", "beta", "strain_energy", "solid_frac", "mnd"]].tail(10))
print("stage switches:", h.loc[h["method"].ne(h["method"].shift()), ["iteration", "method"]])
```

**`*.xdmf`** — the time series. Each step contains `rho` (DG0), `phi` (CG1) and `elem_mask`; add
`write_displacement=True` to also store the displacement field.

**`dblsm_best_result.npy`** (with `store_best_result=True`) — a `DensityLSMBestResult` payload:
`J`, `phi`, `rho`, `mnd`, `solid_frac`, `target_vol_frac`, `step_type`, `iter_num`.

---

### 6. Visualizing and exporting geometry

```python
from cellgen.io import extract_level_set_surface, export_stl, export_function_mesh

# watertight iso-surface of phi = 0 -> STL for printing / CAD
export_stl(phi, filename="cantilever.stl", level_set_value=0.0, grid_resolution=120)

# or get the PyVista object first, to inspect or transform it
surface = extract_level_set_surface(phi, level_set_value=0.0, grid_resolution=120)
print(surface.n_points, "vertices", surface.n_cells, "faces")

# dump the raw field on the native mesh
export_function_mesh(phi, filename="phi.vtu", field_name="phi")
```

Headless PNG snapshots (useful inside batch scripts):

```python
from cellgen.plot import save_levelset_contour_2d

save_levelset_contour_2d(
    msh=problem.msh, phi=phi,
    title="DB-LSM result", output_path="result.png", dpi=300,
)
```

`extract_level_set_surface` pads the domain with an artificial void layer by default
(`pad_boundary=True`), so the iso-surface closes cleanly where the structure meets the boundary —
important for STL export.

---

### 7. Running the full benchmark matrix

Most `demos/` modules are library definitions. The ready-made runners live in `archives/` and are
executed from the repo root (they `chdir` themselves and import `demos.*`):

```bash
export PYTHONPATH=.

# 2D cantilever — every method, same geometry
python archives/Cantilever_example/dblsm_mma_drv_trans_full/sol_mma_bridged.py   # DB-LSM, MMA+grad
python archives/Cantilever_example/dblsm_oc_density_only/sol_density_only.py     # DB-LSM, OC+elem
python archives/Cantilever_example/levelset_method/sol_levelset.py              # classical LSM
python archives/Cantilever_example/odelsm_cantilever/sol_odelsm.py              # ODE-LSD
python archives/Cantilever_example/simp_oc/sol_cantilever_top.py                # SIMP

# 3D cantilever
python archives/Cantilever_3d_example/oc_dblsm_3d/sol_dblsm_3d_oc.py
python archives/Cantilever_3d_example/mma_dblsm_3d/sol_dblsm_3d_mma_bridge.py
python archives/Cantilever_3d_example/simp_cantilever_3d/sol_3d_SIMP.py

# Engineering case (heaviest: 120k hex, run under MPI)
mpirun -n 4 bash -c "PYTHONPATH=. python archives/Alcoa_bracket_3d_example/sol_alcoa_bracket_3d_dblsm.py"
```

Each runner is a ~20-line file: build a config, instantiate the demo class, call `solve()`. Copy one
and edit it to sweep parameters — that is the intended workflow, since there is no CLI.

**Comparing reported compliance fairly.** Different methods report $J$ on different fields. To compare
honestly, re-evaluate every result on a consistently filtered density —
`config.compute_consist_compliance=True` adds a `consist_compliance` column, or call
`cellgen.postprocessing.final_structural_strain_energy` on a saved result.

---

### 8. Advanced recipes

#### Hole nucleation (for the element-wise transfer)

Element-based transfer suppresses interior motion via the boundary factor $\mathcal{B}$, so it can only
nucleate holes near boundaries. Enable the topological-derivative nucleation built into the driver:

```python
problem.solve(driver_config=DensityLSMDriverConfig(
    hole_nucleation=True,
    nucleation_phi_lim=0.98,     # only deep-solid elements are candidates
    nucleation_depth=-0.15,      # phi assigned to nucleated elements
    nucleation_top_frac=0.02,    # nucleate on the worst 2% of candidates
    nucleation_interval=5,
    min_nucleation_iter=5,
))
```

Nucleation is skipped this way for gradient-based transfer: it already nucleates holes on its own, and
extra nucleation can slow convergence or degrade the result (see Fig. 7).

#### Custom objective

Subclass and override `optim_target`. The gripper demos are the reference implementation — they solve
an adjoint problem to maximize output displacement instead of minimizing compliance:

```python
from cellgen.drivers import DensityLSMOptimTargetResult

class MyGripper(DensityLSMOptimProblem):
    def optim_target(self, rho, return_sens=True):
        ...
        return DensityLSMOptimTargetResult(rho_filtered, J, dJ_drho, beta)
```

See `demos/gripper/gripper_dblsm.py`.

#### 3D and MPI

3D problems work unchanged — the same config, larger meshes. Run them with `mpirun`; PyVista/Matplotlib
output is gated on `msh.comm.size == 1`, so in parallel runs rely on the XDMF series and reload it
serially afterwards.

#### Lattice connection

`demos/cell_conn/` requires two `StrutCell` objects plus periodic constraints from `dolfinx_mpc`:

```python
from cellgen.cells import StrutCell
from cellgen.benchmarks import initialize_cell_conn_2d
from cellgen.utils import Region
```

Runners: `archives/single_cell_conn_2d/sol_cell_conn_dblsm.py` (2D) and
`archives/single_cell_conn_3d/DBLSM_result/sol_Octet_Kelvin_DBLSM_3x3.py` (3D). These are the scripts
used to generate the structural dataset in the manuscript.

#### Dataset generation with the best-result sampler

```python
cfg = DensityLSMProblemConfig(
    vol_frac=0.3, max_iterations=120, backend_type="mma-bridged",
    store_best_result=True,
    start_best_sample_iter=10,   # ignore early level-set steps
    best_sample_vf_tol=0.025,    # reject samples off the volume target
    best_result_filename="sample.npy",
    result_dir="dataset/sample_0001/",
)
```

Read it back with `result = np.load("sample.npy", allow_pickle=True).item()`, which returns the
`DensityLSMBestResult` (φ, ρ and metadata).

---

### 9. Pitfalls and gotchas

- **`demos/` is mostly a problem catalogue.** 24 of 29 modules only define a class; running them
  directly writes nothing. Use the `archives/**/sol_*.py` runners, or instantiate + `solve()` yourself.
- **`result_dir` is relative to the process CWD.** Standalone demos and archive runners both `chdir`
  first. If you launch from elsewhere, you will not find your output.
- **Always normalize φ before casting.** `normalize_levelset(phi, h_min, factor)` keeps φ in $[-1,1]$;
  `level_set_to_density` warns when $\max\lvert\phi\rvert > 1.1$.
- **Never use `dolfinx`'s default `LinearProblem.solve()`** for the state solve — see
  [below](#performance-notes-the-linear-solver).
- **`HelmholtzFilter` is currently latent-broken when enabled**: it requires a `bcs` argument that the
  two problem call sites do not pass. It is off by default (`apply_helmholtz_filter=False`), so the
  default path is unaffected. Use `DistanceBasedFilter` for density filtering.
- **`dolfinx_mpc` is optional.** `import cellgen` prints a warning and skips `homo` when it is missing;
  only `cell_conn` benchmarks and homogenization need it.
- **`gripper` package export is incomplete.** `demos/gripper/__init__.py` exports only
  `GripperSIMPProblem`; import `GripperDBLSMProblem` from `demos.gripper.gripper_dblsm`.
- **`works/mbb_beam_examples/DBLSM/more_holes.py` has a stale import path** into `archives`; the correct
  import is `from demos.mbb_beam import MBBDensityLSMProblem`.
- **`demos/catilever_bridged_test/` has no `__init__.py`** (note the repo's spelling) — intentional, it
  is not part of the `demos` package, so you cannot import it as `demos.catilever_bridged_test.*`.
- **Experimental / legacy modules** that are not wired into the main path: `cellgen/top/ground_structure.py`
  (unstructured helpers marked *Unchecked*), `cellgen/top/lsm_density.density_to_level_set`
  (deprecated), `cellgen/sdf/mesh_gen_2d.py`, `cellgen/filters/distance_filters.BinomialSensitivityFilter`,
  `cellgen/postprocessing/floating_struct_removal.py`, and everything in `backup/`.
  `TRUSS_Documentation.md` documents `generateTRUSS`, which now only exists in `backup/conn/`.

---

## Performance notes: the linear solver

Do **not** use dolfinx's default `LinearProblem.solve()` to write `compute_displacement` — the default
Krylov settings are unsuitable here. Either configure PETSc explicitly:

```python
problem = LinearProblem(
    a, L, bcs=self.bcs, petsc_options_prefix="fem",
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
)
```

or use the cached solver shipped with the package, which is what every demo does:

```python
from cellgen.utils import solve_linear_problem

u = fem.Function(self.V2)  # container of result
solve_linear_problem(a, L, u, bcs=self.bcs)
```

For repeated solves with a fixed operator, reuse the factorization:

```python
from cellgen.utils import LinearSolver

solver = LinearSolver(comm=msh.comm, a=a, bcs=self.bcs)
solver.solve(L_form=L_form, u=u)   # factorizes once, reuses afterwards
```

Reference timings from the manuscript (2D cantilever, FEniCSx 0.10, Intel Xeon Platinum 8368Q):

| Method | s / iteration |
| --- | --- |
| SIMP (OC) | 0.034 |
| SIMP (MMA) | 0.090 |
| **DB-LSM (OC + element transfer)** | **0.049** |
| **DB-LSM (MMA + gradient transfer)** | **0.070** |
| Classical LSM | 0.128 |

---

## Building the documentation

The API reference is generated with **Sphinx + `autodoc`** from the `cellgen` docstrings.
`docs/source/` holds `conf.py` plus the pre-generated RST stubs, and `docs/proofs/` holds a derivation.

### Prerequisites

```bash
pip install -r requirements.txt      # Sphinx, myst-parser, pydata-sphinx-theme
```

`requirements.txt` is documentation-first — it does not install the FEniCSx runtime, so install that
separately (see [Installation](#installation)). `autodoc` imports `cellgen` to introspect it, and
`cellgen/__init__.py` pulls in `cellgen.mechanics`, which does `from dolfinx import fem` at module
level — so **FEniCSx must be importable to build the docs**. `autodoc_mock_imports` only stubs the
optional extras (`gmsh`, `cellgen.top`, `microgen`, `cadquery`, `OCP`).

### Build

```bash
cd docs
make html
```

`conf.py` does not modify `sys.path`, but the `Makefile` exports `PYTHONPATH` to the repository root
itself, so no manual environment setup is required. The `html` target depends on `apidoc`, so the RST
stubs are regenerated before the HTML is built.

The result lands in `docs/build/html/` (gitignored) — open `docs/build/html/index.html`.

### Windows

`docs/make.bat` is a thin `sphinx-build` wrapper that **neither regenerates the stubs nor sets
`PYTHONPATH`**, so on Windows run the two steps explicitly:

```powershell
cd docs
$env:PYTHONPATH = ".."
sphinx-apidoc -f -o source ../cellgen ../cellgen/tests ../microgen
sphinx-build -M html source build
```

(PowerShell's `PYTHONPATH=.. make html` form does not work — that is POSIX shell syntax. If you have
GNU make available, e.g. via WSL or Git Bash, `make html` is the simplest route.)

### Regenerating the API stubs only

```bash
cd docs
make apidoc
```

This runs `sphinx-apidoc -f -o source ../cellgen "../cellgen/tests" "../microgen"`: `-f` overwrites
stale stubs, and the exclusions keep only the main package documented.

If the package layout changes substantially, refresh from the repository root instead:

```bash
PYTHONPATH=. sphinx-nested-apidoc -f -o docs/source cellgen cellgen/tests microgen
```

### Notes

- `docs/proofs/OC_Asymptotic_Proof.pdf` contains the derivation behind the OC asymptotic update
  implemented in `cellgen/optim/oc.py`.
- `docs/source/conf.py` still carries the legacy project name (`project = 'TopoCellGeneration'`), so
  the rendered site title does not yet read "DB-LSM".
- Because `cellgen.top` is in `autodoc_mock_imports`, that subpackage's API is not introspected — the
  level-set/density casting reference has to be read from the source or this README.

---

## Citing DB-LSM

### The paper

> Xue, Y., Yang, W., Zhao, Z., and Chen, S. — *A density-bridged level-set framework for
> smooth-boundary topology optimization.* Submitted to **Structural and Multidisciplinary
> Optimization** (under review).

```bibtex
@article{xueDensityBridgedLevelSet2026,
  title   = {A density-bridged level-set framework for smooth-boundary topology optimization},
  author  = {Xue, Yinwu and Yang, Weizhu and Zhao, Zhenan and Chen, Shikun},
  journal = {Structural and Multidisciplinary Optimization},
  note    = {Under review},
  year    = {2026}
}
```

The manuscript abstract states the code is open-sourced at
<https://github.com/FRIEDparrot/DB-LSM>.

### The software

`CITATION.cff` provides machine-readable metadata; GitHub's "Cite this repository" button reads it.
The archived software has a persistent concept DOI,
[10.5281/zenodo.24718198](https://doi.org/10.5281/zenodo.24718198), which resolves to the latest
version (currently v1.0.3, version DOI [10.5281/zenodo.24718199](https://doi.org/10.5281/zenodo.24718199)).

```bibtex
@software{parrotDBLSM,
  title        = {{DB-LSM}: Density-Bridged Level-Set Method},
  author       = {Parrot, Fried},
  year         = {2026},
  url          = {https://github.com/FRIEDparrot/DB-LSM},
  doi          = {10.5281/zenodo.24718198},
  version      = {1.0.3},
  license      = {AGPL-3.0-only},
  organization = {Northwestern Polytechnical University}
}
```

### Method lineage

DB-LSM stands on the following work; these are the references the implementation follows most closely.

| Contribution                                                          | Reference                                                                                                                                            |
| --------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| Level-set method for structural topology optimization                 | [Wang, Wang & Guo (2003)](https://doi.org/10.1016/S0045-7825(02)00559-5) — *CMAME* 192:227–246                                                       |
| Level-set + sensitivity analysis                                      | [Allaire, Jouve & Toader (2004)](https://doi.org/10.1016/j.jcp.2003.09.032) — *JCP* 194:363–393                                                      |
| SIMP material distribution                                            | [Bendsøe (1989)](https://doi.org/10.1007/BF01650949) — *Struct. Optim.* 1:193–202                                                                    |
| **Density method → level-set via cut elements** (closest predecessor) | [Andreasen, Elingaard & Aage (2020)](https://doi.org/10.1007/s00158-020-02527-1) — *SMO* 62:685–707                                                  |
| **ODE-driven level-set density method** (ODE-LSD baseline)            | [Liu et al. (2021)](https://doi.org/10.1016/j.cma.2021.114159) — *CMAME* 387:114159                                                                  |
| Density/sensitivity filters                                           | [Bourdin (2001)](https://doi.org/10.1002/nme.116) — *IJNME* 50:2143–2158; [Sigmund (2001)](https://doi.org/10.1007/s001580050176) — *SMO* 21:120–127 |
| Threshold projection                                                  | [Wang, Lazarov & Sigmund (2011)](https://doi.org/10.1007/s00158-010-0602-y) — *SMO* 43:767–784                                                       |
| Hilbertian velocity extension                                         | [De Gournay (2006)](https://doi.org/10.1137/050624108) — *SIAM J. Control Optim.* 45:343–367                                                         |
| Topological derivative for hole nucleation                            | [Burger, Hackl & Ring (2004)](https://doi.org/10.1016/j.jcp.2003.09.033) — *JCP* 194:344–362                                                         |
| RBF-parametric level sets (alternative LSM family)                    | [Wang & Wang (2005)](https://doi.org/10.1002/nme.1536) — *IJNME*                                                                                     |
| Level-set methods review                                              | [van Dijk et al. (2013)](https://doi.org/10.1007/s00158-013-0912-y) — *SMO*                                                                          |
| Multilattice embedding (application motivation)                       | [Sanders, Pereira & Paulino (2021)](https://doi.org/10.1126/sciadv.abf4838) — *Sci. Adv.* 7:eabf4838                                                 |
| FEniCSx / DOLFINx                                                     | [Baratta et al. (2023)](https://doi.org/10.5281/zenodo.10447666)                                                                                     |

The full bibliography (including the Allen–Cahn and TopCut references) is in the manuscript's
`DB_LSM.bib`.

---

## License and contact

Released under the **GNU Affero General Public License v3.0** — see [LICENSE](LICENSE). AGPL means
network use counts as distribution: if you run a modified DB-LSM as a service, you must offer the
source.

- **Author:** Fried Parrot (Yinwu Xue) — Northwestern Polytechnical University
- **Email:** friedparrot@mail.nwpu.edu.cn
- **ORCID:** [0009-0008-2937-2509](https://orcid.org/0009-0008-2937-2509)
- **Issues:** <https://github.com/FRIEDparrot/DB-LSM/issues>

Bug reports and questions are still answered here even though active development has moved on — see
the [notice at the top](#db-lsm).
