"""Scheduler compatibility and closed formal gate."""
import unittest

from train import prepare
from training_config import load_config, validate_config


class ImageInfraTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config("configs/smoke_tiny.yaml")
        self.cfg["device"]["device"] = "cpu"

    def test_schedule(self):
        for floor in (None, 0, 1e-5):
            if floor is not None:
                self.cfg["training"]["eta_min"] = floor
            trainer, _, _ = prepare(self.cfg)
            for _ in range(self.cfg["training"]["num_steps"]):
                trainer.optimizer.step()
                trainer.scheduler.step()
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], floor or 0)

    def test_invalid(self):
        for value in (-1, .1, False, True, "0", None, float("nan"), float("inf")):
            self.cfg["training"]["eta_min"] = value
            with self.assertRaisesRegex(ValueError, "eta_min"):
                validate_config(self.cfg)
        self.cfg["training"].update(scheduler=None, eta_min=0)
        with self.assertRaisesRegex(ValueError, "eta_min"):
            validate_config(self.cfg)

    def test_closed(self):
        self.cfg["experiment"]["kind"] = "formal"
        self.cfg["training"]["eta_min"] = 1e-5
        with self.assertRaises(ValueError):
            prepare(self.cfg)
