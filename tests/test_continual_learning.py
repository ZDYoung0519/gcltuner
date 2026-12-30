import unittest
from types import SimpleNamespace

import torch

from gcltuner.engine.hooks import ContinualLearningHook
from gcltuner.model import LLaVAModel
from gcltuner.model.mixins import ContinualLearningMixin


class RecordingModel(ContinualLearningMixin, torch.nn.Module):
    def before_task(self, runner):
        runner.events.append("before")

    def after_task(self, runner):
        runner.events.append("after")


class LifecycleTest(unittest.TestCase):
    def test_dispatch(self):
        self.assertTrue(issubclass(LLaVAModel, ContinualLearningMixin))
        hook = ContinualLearningHook()
        for model in (RecordingModel(), torch.nn.DataParallel(RecordingModel())):
            runner = SimpleNamespace(model=model, events=[])
            hook.before_train(runner)
            runner.events.append("train")
            hook.after_train(runner)
            self.assertEqual(runner.events, ["before", "train", "after"])

    def test_optional_callbacks(self):
        hook = ContinualLearningHook()
        for model in (ContinualLearningMixin(), torch.nn.Module()):
            runner = SimpleNamespace(model=model)
            hook.before_train(runner)
            hook.after_train(runner)


if __name__ == "__main__":
    unittest.main()
