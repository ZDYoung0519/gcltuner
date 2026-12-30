from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper

from gcltuner.model.mixins import ContinualLearningMixin


class ContinualLearningHook(Hook):
    """Dispatch one task per MMEngine training loop."""

    @staticmethod
    def _get_model(runner):
        model = runner.model
        while is_model_wrapper(model):
            model = model.module
        return model

    def before_train(self, runner) -> None:
        model = self._get_model(runner)
        if isinstance(model, ContinualLearningMixin):
            model.before_task(runner)

    def after_train(self, runner) -> None:
        model = self._get_model(runner)
        if isinstance(model, ContinualLearningMixin):
            model.after_task(runner)
