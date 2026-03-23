import matplotlib
from pathlib import Path

import os
os.chdir(os.path.dirname(__file__))

def test_scheduler_compare_and_plots():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cellgen.schedulers.density_lsm_scheduler import (
        DensityLSMScheduler,
        DensityLSMSchedulerConfig,
        SchedulerStage,
        UpdateStepType,
    )

    cfg = DensityLSMSchedulerConfig(
        max_iterations=30,
        density_reinit_interval=5,
        level_set_reinit_interval=3,
        compare_interval=6,
        density_iteration_prop=0.3,
        heuristic_prop=0.4,
        beta_init=2.0,
        beta_max=6.0,
        delta_beta_slow=1.0,
        delta_beta_fast=1.5,
        plateau_window=4,
        plateau_mean_threshold=1.0e-3,
        plateau_cv_threshold=1.0,
    )

    scheduler = DensityLSMScheduler(cfg)
    betas: list[float] = []
    stages: list[SchedulerStage] = []
    compares: list[bool] = []

    for _ in range(cfg.max_iterations):
        stage = scheduler.stage
        step_type = UpdateStepType.DENSITY if stage != SchedulerStage.LEVEL_SET else UpdateStepType.LEVEL_SET
        objective = 1.0 / float(scheduler.iteration + 1)

        decision = scheduler.step(step_type, objective)
        betas.append(scheduler.get_beta())
        stages.append(stage)
        compares.append(decision.should_compare)

    density_compares = [compares[idx] for idx, st in enumerate(stages) if st == SchedulerStage.DENSITY]
    heuristic_compares = [compares[idx] for idx, st in enumerate(stages) if st == SchedulerStage.HEURISTIC]
    level_set_compares = [compares[idx] for idx, st in enumerate(stages) if st == SchedulerStage.LEVEL_SET]

    assert not any(density_compares), "Compare should not trigger in the density stage"
    assert any(heuristic_compares), "Compare should trigger during the heuristic stage"
    assert not any(level_set_compares), "Compare should not trigger in the level-set stage"

    iterations = list(range(cfg.max_iterations))
    stage_numeric = [0 if st == SchedulerStage.DENSITY else 1 if st == SchedulerStage.HEURISTIC else 2 for st in stages]

    fig, (ax_beta, ax_stage) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax_beta.plot(iterations, betas, marker="o", linewidth=1.5)
    ax_beta.set_ylabel("beta")
    ax_beta.grid(True, linestyle="--", alpha=0.5)

    ax_stage.step(iterations, stage_numeric, where="post")
    ax_stage.set_yticks([0, 1, 2], labels=["density", "heuristic", "level_set"])
    ax_stage.set_xlabel("iteration")
    ax_stage.set_ylabel("stage")
    ax_stage.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    plot_path = Path("density_lsm_scheduler_curves.png")
    fig.savefig(plot_path)
    plt.close(fig)

    assert plot_path.exists(), "Plot file should be created"

if __name__ == "__main__":
    test_scheduler_compare_and_plots()