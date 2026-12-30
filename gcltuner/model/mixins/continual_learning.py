class ContinualLearningMixin:
    """Optional task callbacks. Each training process handles one task."""

    def before_task(self, runner) -> None:
        """Run on each rank after setup and resume, before the first iteration."""

    def after_task(self, runner) -> None:
        """Run on each rank after training. Persist any new state explicitly."""
