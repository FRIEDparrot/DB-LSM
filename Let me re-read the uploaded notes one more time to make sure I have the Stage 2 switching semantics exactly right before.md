Let me re-read the uploaded notes one more time to make sure I have the Stage 2 switching semantics exactly right before rewriting.Good. I now have full clarity. Let me rewrite everything cleanly.

------

## Corrected description of the flowchart

The image shows **three columns** representing three update paths, with a **common entry** at the top and a **scheduler** that switches between them at runtime.

**Common entry (top two boxes):** "original level set" → "level set field". This is the starting φ that feeds all three paths.

**Column 1 — density-type backend (e.g. OC), left column:** Forward cast `φ→ρ` produces "Density Field". The chain-rule Jacobian `∂ρ/∂φ` is also produced by the cast but **discarded** here — the density backend cannot use it. "Density Objective & Gradient J, dJ/dρ" is computed, then "Update density field" runs the OC step on ρ. Periodically, "reinitialize every several epochs" triggers `backward_cast(ρ→φ)` + φ-renormalization to produce "new Level Set". Forward cast is called **only at reinit steps**, not every epoch.

**Column 2 — gradient-type backend (e.g. MMA), middle column:** The same forward cast also produces `∂ρ/∂φ` which is **consumed** here. "Compute Derivative dJ/dφ" chains `dJ/dρ · ∂ρ/∂φ` elementwise. "Update level set Field" runs MMA (or similar) **directly on φ** — the design variable is φ, not ρ. No `backward_cast` is ever called. Forward cast is called **every epoch** because φ changes each step.

Columns 1 and 2 are **mutually exclusive alternatives** for the same density-bridge family. Which one is active is determined at construction by `backend_type` and never changes at runtime.

**Column 3 — pure LSM velocity path, right column:** "Shape Sensitivity β = −½σ:ε" is computed as a by-product of any `optim_target` call in either column 1 or 2. It feeds "Velocity Field V_n" via the Hilbertian extension solve. "Update by velocity" performs Hamilton-Jacobi advection on φ. "Reinitialize every several epochs" is a φ signed-distance reinit, no casting involved.

**The heuristic switching (Stage 2):** At each plateau event, the scheduler triggers a comparison between the currently active path (column 1 **or** column 2, depending on backend type) and column 3. Based on OIA/TAI metrics, the driver **actually switches** the active update method between the density-bridge family (whichever column is applicable) and the LSM velocity path (column 3). This switch is **bidirectional** — if LSM is currently active and plateaus, it can switch back to the density-bridge path. The comparison is run once at Stage 2 entry, then again at each plateau.

**Stage 3** begins with the density-bridge path still active and β ramping fast, before eventually committing to column 3 permanently under the deferred-switch logic.

------

## Corrected comprehensive driver design prompt---



## Driver class design prompt (corrected)

------

### The three columns and their roles

**Column 1 — density-type backend (e.g. OC):** Operates in ρ-space. `forward_cast(φ→ρ)` is called only at reinit steps; between reinits the backend holds and updates ρ internally via OC. `∂ρ/∂φ` from `ForwardCastResult.sensitivity` is discarded. At each reinit, `backward_cast(ρ→φ)` is called, φ is renormalized and clipped to `(-1,1)`, Allen-Cahn filter is applied.

**Column 2 — gradient-type backend (e.g. MMA):** Operates in φ-space. `forward_cast(φ)` is called **every epoch** to obtain both ρ and `∂ρ/∂φ`. The chain-rule gradient `dJ/dφ = dJ/dρ · ∂ρ/∂φ` (elementwise DG0) is computed and passed to MMA which updates φ directly. `backward_cast` is never called. φ reinit (signed-distance restoration) is done every `level_set_reinit_interval` epochs.

Columns 1 and 2 are **mutually exclusive** — which one is active is fixed at construction by `backend.backend_type` and never changes at runtime. Together they form the **density-bridge family**.

**Column 3 — LSM velocity path:** `shape_sensitivity β_sens = −½σ:ε` is always computed as a by-product of `optim_target`, regardless of which column is active. Column 3 uses it to build `V_n` via the Hilbertian extension solve, then advances φ by Hamilton-Jacobi advection `φ ← φ − dt · V_n · |∇φ|`. φ reinit every `level_set_reinit_interval` epochs. No casting of any kind.

The **heuristic switching in Stage 2** toggles the active update path between the density-bridge family (col 1 or col 2, whichever is applicable) and col 3. This is the core of the heuristic.


### Stage 1 — pure density-bridge (frozen β)

Only the density-bridge path (col 1 or col 2 per backend type) runs. β is frozen at `β_init` (e.g. 8.0). No plateau detection is active. No gradient comparison. The goal is coarse topological exploration. For the density backend, `forward_cast` is called once at the start and then once per reinit. For the gradient backend, `forward_cast` is called every epoch.

------

### Stage 2 — heuristic exploration (slow β ramp, bidirectional switching)

**At Stage 2 entry (once):** Before the first epoch of Stage 2, the driver runs a single comparison step: it evaluates one step of the density-bridge path (computing `dJ/dρ` or `dJ/dφ` depending on backend) and one step of the LSM velocity path (computing `V_n` from `β_sens`). It computes OIA and TAI for both directions and sets `_lsm_active` to whichever yields better projected improvement. This is the first TAI trigger point.

**Each epoch:** Dispatch based on `_lsm_active`:

- `_lsm_active = False` → run col 1 or col 2 (same per-epoch logic as Stage 1, plus slow β ramp).
- `_lsm_active = True` → run col 3: compute `V_n` from `β_sens`, HJ advect φ, reinit at interval.

In both cases, `β_sens` is always computed from `optim_target` regardless of which path is active, since it is needed for any potential switch evaluation.

**At each plateau event (`decision.should_compare_gradients` is True):** The driver performs a bidirectional comparison:

1. Evaluate the *other* path's candidate update (the one currently inactive) using the already-computed `dJ/dρ`/`dJ/dφ` or `β_sens` as appropriate.
2. Compute OIA comparing projected objective improvement of the active path vs the other path.
3. Compute TAI (second TAI trigger point category).
4. **If the other path is better: toggle `_lsm_active`.** The switch is real and immediate.
5. If neither is clearly better (OIA within a tolerance band): keep current path and do not toggle.
6. If `decision.objective_cv` has exceeded `cv_threshold` for two consecutive plateau windows: the current path is oscillating, apply β rollback (`β ← β × beta_rollback_factor`) and pause the β ramp for `min_plateau_interval` epochs, regardless of which path is active.

The bidirectional toggle means that in Stage 2 the active path can alternate multiple times between the density-bridge family and col 3. This is intentional — it is the heuristic exploration.

------

Only Stage 3 needs fixing. Here is the corrected Stage 3 section — everything else in the prompt stands unchanged.

--- 

### Stage 3 — deferred commit to LSM *(corrected)*

Stage 3 **forces the density-bridge path active** regardless of what `_lsm_active` was at the end of Stage 2. `_lsm_active` is reset to False and `_s3_plateau_count` is reset to 0 at Stage 3 entry. β ramps by `Δβ_fast` per epoch. `shape_sensitivity β_sens` is always computed.

**Deferred switch logic:** The switch to the permanent LSM commit does not happen immediately at Stage 3 entry — the density-bridge path continues running and sharpening the interface under the fast β ramp. The commit fires on the **first plateau event** detected in Stage 3:

- On the **first plateau** (`_s3_plateau_count` becomes 1): trigger the permanent LSM commit immediately. Set `_lsm_active = True` permanently; clamp β to `β_max`. This is the normal, healthy path.
- If `scheduler.iteration >= force_switch_threshold × config.max_iterations` is reached **before any plateau is detected** in Stage 3 (`_s3_plateau_count == 0`): force the commit anyway, but emit a structured warning stored on the driver as `self.forced_switch_warning = True` with message: *"Stage 3 forced LSM switch at iter {iter} ({pct:.0f}% of budget) without detecting a plateau. The density field may not have converged sufficiently before LSM handoff; result quality may be degraded."*

Once LSM is committed in Stage 3 it is permanent. No further switching occurs. The loop runs col 3 until convergence or `max_iter`.

**The `_check_stage3_switch` method** should therefore implement:

```python
def _check_stage3_switch(self, decision):
    cfg = self.config
    # forced threshold check (no plateau reached yet)
    force = (
            self.scheduler.iteration >= cfg.force_switch_threshold * cfg.max_iterations
            and self._s3_plateau_count == 0
    )
    if force:
        self.forced_switch_warning = True
        warnings.warn(
            f"Stage 3 forced LSM switch at iter {self.scheduler.iteration} "
            f"({self.scheduler.iteration / cfg.max_iterations:.0%} of budget) "
            "without detecting a plateau. Result quality may be degraded."
        )
        self._commit_s3_lsm()
        return
    # normal path: switch on first plateau
    if decision.plateau:
        self._s3_plateau_count += 1
        # compute TAI at this plateau event (trigger point 3)
        self._update_tai()
        self._commit_s3_lsm()


def _commit_lsm(self):
    self._lsm_active = True
    self._s3_committed = True
    self._beta = min(self._beta, self.config.beta_max)
    self.backend_type.set_beta(self._beta)
```
------

### β schedule summary

| Stage   | Phase                 | Rule                                                         |
| ------- | --------------------- | ------------------------------------------------------------ |
| Stage 1 | any                   | Frozen at `β_init`                                           |
| Stage 2 | density-bridge active | `β += Δβ_slow` per epoch; rollback on CV oscillation         |
| Stage 2 | col 3 active          | β still advances (it affects forward cast for objective eval) |
| Stage 3 | density-bridge forced | `β += Δβ_fast` per epoch                                     |
| Stage 3 | post-commit LSM       | `β = min(β, β_max)`, held fixed                              |

`backend.set_beta(β)` is called at the top of every epoch before any cast.

------

### TAI computation trigger points

1. Stage 2 entry comparison (once).
2. Every plateau-triggered comparison event in Stage 2 (`decision.should_compare_gradients`).
3. Every Stage 3 plateau event that increments `_s3_plateau_count`.
4. Every reinit step (`scheduler.should_reinitialize()`).

Never computed outside these four triggers.

------

### Class skeleton

```python
@dataclass
class DensityLSMDriverConfig:
    beta_init: float = 8.0
    beta_max: float = 30.0
    delta_beta_slow: float = 0.3
    delta_beta_fast: float = 1.5
    beta_rollback_factor: float = 0.85
    hj_dt: float = 0.1
    force_switch_threshold: float = 0.90
    oia_tolerance: float = 0.02       # min relative OIA margin to trigger switch
    consecutive_cv_excess_limit: int = 2


class DensityLSMDriver:
    def __init__(
        self,
        problem: DensityLevelSetOptimProblem,
        backend: DensityLSMBackend,       # density OR gradient, fixed at construction
        scheduler: DensityLSMScheduler,
        config: DensityLSMDriverConfig = None,
    ):
        self._lsm_active: bool = False    # toggles in Stage 2; forced False at Stage 3 entry
        self._s3_plateau_count: int = 0
        self._s3_committed: bool = False  # True once permanent LSM commit fires in Stage 3
        self.forced_switch_warning: bool = False
        self._beta: float = config.beta_init
        self._consecutive_cv_excess: int = 0
        self._last_tai: float | None = None
        self._prev_interface_area: float | None = None
        self._last_J: float | None = None

    def solve(self, max_epoch: int) -> fem.Function:
        # init φ; set_beta; open XDMF
        # run Stage 2 entry comparison before first Stage 2 epoch
        for epoch in range(max_epoch):
            decision = self.scheduler.step(objective=self._last_J)
            self._update_beta(decision)
            self._enforce_stage3_entry(decision)    # reset _lsm_active at Stage 3 entry
            if not self._lsm_active:
                self._density_bridge_epoch(decision, epoch)
            else:
                self._lsm_epoch(decision, epoch)
            if decision.should_compare_gradients:   # Stage 2 bidirectional comparison
                self._heuristic_compare_and_switch(decision)
            if decision.stage == SchedulerStage.LEVEL_SET and not self._s3_committed:
                self._check_stage3_switch(decision)  # deferred commit logic
            if self.scheduler.should_reinitialize():
                self._reinitialize(decision)         # TAI trigger point
            self._log_history(epoch, decision)
        return self._phi

    def _density_bridge_epoch(self, decision, epoch):
        """Col 1 (OC on ρ) or col 2 (MMA on φ) depending on backend_type."""

    def _lsm_epoch(self, decision, epoch):
        """Col 3: V_n from β_sens, HJ advect φ, reinit at interval."""

    def _heuristic_compare_and_switch(self, decision):
        """
        Stage 2 bidirectional switch.
        Evaluate other path's candidate; compute OIA + TAI.
        Toggle _lsm_active if other path is better by > oia_tolerance.
        Apply β rollback if consecutive CV excess >= limit.
        """

    def _check_stage3_switch(self, decision):
        """
        Stage 3 deferred commit.
        Count plateau events; switch permanently on count >= 2 or force threshold.
        Emit forced_switch_warning when threshold fires first.
        """

    def _update_beta(self, decision):
        """β schedule dispatcher; calls backend.set_beta(β)."""

    def _reinitialize(self, decision):
        """
        Density backend: backward_cast + φ renorm + Allen-Cahn.
        Gradient/LSM backend: φ signed-distance reinit + Allen-Cahn.
        Compute TAI here.
        """

    def _run_stage2_entry_comparison(self):
        """Run once at Stage 2 entry. Sets initial _lsm_active."""
```

------

### Key invariants

| Invariant                | Rule                                                         |
| ------------------------ | ------------------------------------------------------------ |
| `backend_type`           | Fixed at construction; never changes at runtime              |
| `forward_cast` frequency | Density backend: once per reinit. Gradient backend: every epoch. Always in LSM mode for objective eval. |
| `backward_cast`          | Only in density-backend reinit steps. Never in gradient backend or LSM mode. |
| `∂ρ/∂φ`                  | Consumed only by gradient backend. Discarded by density backend. |
| `β_sens`                 | Always computed by `optim_target` regardless of active path, since it feeds any potential switch evaluation. |
| Stage 2 switching        | Real bidirectional toggle between density-bridge family and col 3, based on OIA + TAI. |
| Stage 3 entry            | `_lsm_active` forced to False; `_s3_plateau_count` reset to 0. |
| Stage 3 switching        | Deferred: first plateau skipped; commit on count ≥ 2 or force threshold. Once committed, permanent. |
| Forced switch warning    | Emitted only when force threshold fires before count ≥ 2.    |
| TAI                      | Computed only at the four defined trigger points. Never per-epoch. |
| Allen-Cahn               | Applied to φ after every φ-modifying reinit or HJ advection step. Never to ρ. |