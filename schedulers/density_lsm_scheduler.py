from dataclasses import dataclass



@dataclass
class DensityLSMSchedulerConfig:
    """
    Configuration for DensityLSMScheduler.
    """
    max_iterations: int = 100
    reinit_interval: int = 10
    density_iteration_prop: float = 0.3   #


class DensityLSMScheduler:
    """
    Scheduler for density-based level-set optimization.
    This scheduler manages the optimization flow, including when to perform
    density updates and level-set reinitialization.
    """
    def __init__(self, config: DensityLSMSchedulerConfig):
        self.config = config
        self.iteration = 0
        self._density_update = True   #

    @property
    def density_update(self) -> bool:
        return self._density_update

    @property
    def level_set_update(self) -> bool:
        return not self._density_update

    def should_update_density(self) -> bool:
        """
        Determine if the density should be updated at the current iteration.
        """
        return self.iteration < int(self.config.max_iterations * self.config.density_iteration_prop)

    def should_reinitialize(self) -> bool:
        """
        Determine if the level-set function should be reinitialized at the current iteration.
        """
        return self.iteration > 0 and self.iteration % self.config.reinit_interval == 0

    def step(self, ):
        """
        Advance the scheduler to the next iteration.
        """
        self.iteration += 1