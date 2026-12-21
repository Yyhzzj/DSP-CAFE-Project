"""Verify the weighted loss factory and its shared frequency configuration."""

import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch

from losses import build_loss, validate_loss
from metrics.frequency_metrics import make_1d_frequency_masks, make_2d_frequency_masks
from train import prepare
from training_config import load_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class WeightedFFTLossTests(unittest.TestCase):
    def setUp(self):
        self.params = {"band_weights": {"low": 1, "mid": 1, "high": 2}, "mix": 0.5}
        self.config = {
            task: load_config(CONFIGS / f"smoke_frequency_{task}.yaml")
            for task in ("signal", "image")
        }

    def context(self, task):
        cfg = self.config[task]
        return {"task_type": task, "data": cfg["data"], "evaluation": cfg["evaluation"]}

    def test_weights_follow_shared_band_masks(self):
        params = {**self.params, "band_weights": {"low": 1, "mid": 2, "high": 4}}
        for task in ("signal", "image"):
            with self.subTest(task=task):
                context = deepcopy(self.context(task))
                data = context["data"]
                boundaries = context["evaluation"]["frequency"]["boundaries"]
                if task == "signal":
                    data.update(n=80, sample_rate_hz=40)
                    boundaries[:] = [5, 12]
                    frequency, masks = make_1d_frequency_masks(
                        data["n"], data["sample_rate_hz"], boundaries_hz=boundaries,
                    )
                    # Exact boundary bins belong to the higher of the adjacent bands.
                    self.assertEqual(int((masks["mid"] & (frequency.abs() == 5)).sum()), 2)
                    self.assertEqual(int((masks["high"] & (frequency.abs() == 12)).sum()), 2)
                else:
                    data["grid_shape"] = [7, 11]
                    _, masks = make_2d_frequency_masks(data["grid_shape"], boundaries=boundaries)
                validate_loss("fft_weighted", params, **context)
                criterion = build_loss("fft_weighted", params, **context)
                raw = 1.0 + masks["mid"].to(torch.float64) + 3 * masks["high"].to(torch.float64)
                torch.testing.assert_close(criterion.weight, raw / raw.mean())
                self.assertEqual(criterion.weight.device.type, "cpu")
                self.assertEqual(criterion.input_layout, task)

    def test_invalid_loss_params(self):
        for weights in (
            {"low": 1, "mid": 1},
            {"low": 1, "mid": 1, "high": 2, "extra": 1},
            {"low": 0, "mid": 0, "high": 0},
            *({"low": 1, "mid": 1, "high": value}
              for value in (-1, True, "2", math.nan, math.inf, 10**500)),
        ):
            with self.subTest(weights=weights):
                with self.assertRaisesRegex(ValueError, "band_weights"):
                    validate_loss("fft_weighted", {**self.params, "band_weights": weights},
                                  **self.context("signal"))
        for mix in (-0.1, 1.01, True, "0.5", math.nan, math.inf):
            with self.subTest(mix=mix):
                with self.assertRaisesRegex(ValueError, "mix"):
                    validate_loss("fft_weighted", {**self.params, "mix": mix},
                                  **self.context("signal"))
        with self.assertRaisesRegex(ValueError, "exactly"):
            validate_loss("fft_weighted", {**self.params, "boundaries": [10, 25]},
                          **self.context("signal"))

    def test_requires_complete_frequency_config(self):
        for frequency in (None, {}, {"boundaries": [10, 25]}, {"relative_energy_tol": 0}):
            with self.subTest(frequency=frequency):
                context = {**self.context("signal"), "evaluation": {"frequency": frequency}}
                with self.assertRaisesRegex(ValueError, r"evaluation\.frequency"):
                    build_loss("fft_weighted", self.params, **context)
        with self.assertRaisesRegex(ValueError, "experiment.task_type and data"):
            validate_loss("fft_weighted", self.params)

    def test_rejects_invalid_geometry_frequency_edges_and_tolerance(self):
        for task, section, key, value in (
            ("signal", "data", "n", 0),
            ("signal", "data", "sample_rate_hz", math.inf),
            ("image", "data", "grid_shape", [8, True]),
            ("signal", "frequency", "boundaries", [10, 64]),
            ("image", "frequency", "boundaries", [0.25, 1.0]),
            ("image", "frequency", "relative_energy_tol", True),
        ):
            with self.subTest(task=task, key=key):
                context = deepcopy(self.context(task))
                fields = context["data"] if section == "data" else context["evaluation"]["frequency"]
                fields[key] = value
                with self.assertRaisesRegex(ValueError, key):
                    validate_loss("fft_weighted", self.params, **context)

    def test_requires_positive_weight_on_actual_grid(self):
        context = deepcopy(self.context("image"))
        context["data"]["grid_shape"] = [1, 1]
        params = {**self.params, "band_weights": {"low": 0, "mid": 1, "high": 2}}
        with self.assertRaisesRegex(ValueError, "positive entry"):
            build_loss("fft_weighted", params, **context)

    def test_public_trainer_with_weighted_criterion_on_cpu(self):
        for task in ("signal", "image"):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as temp:
                cfg = deepcopy(self.config[task])
                if task == "image":
                    cfg["model"] = load_config(CONFIGS / "smoke_cafe.yaml")["model"]
                cfg["device"]["device"] = "cpu"
                cfg["output"]["root"] = temp
                trainer, coords, target = prepare(cfg)
                spec = {"name": "fft_weighted", "params": self.params}
                trainer.criterion = build_loss(**spec, **self.context(task)).to(coords.device)
                trainer.config["loss"] = spec

                history = trainer.fit(coords, target)
                self.assertEqual(history[-1]["step"], 5)
                self.assertTrue(math.isfinite(history[-1]["loss"]))
                self.assertNotEqual(history[-1]["loss"], history[-1]["train_mse"])
                self.assertTrue((trainer.output_dir / "metrics.csv").is_file())
                state = torch.load(trainer.output_dir / "last_model.pth", weights_only=True)
                self.assertEqual(state["metrics"], history[-1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_matches_cpu_weighted_loss_and_gradient(self):
        generator = torch.Generator().manual_seed(42)
        for task, shape in (("signal", (1, 1, 128)), ("image", (1, 3, 8, 12))):
            with self.subTest(task=task):
                criterion = build_loss("fft_weighted", self.params, **self.context(task))
                prediction = torch.randn(shape, generator=generator, requires_grad=True)
                target = torch.randn(shape, generator=generator)
                cpu_value = criterion(prediction, target)
                cpu_grad, = torch.autograd.grad(cpu_value, prediction)
                gpu_prediction = prediction.detach().to("cuda").requires_grad_()
                gpu_value = criterion.to("cuda")(gpu_prediction, target.to("cuda"))
                gpu_grad, = torch.autograd.grad(gpu_value, gpu_prediction)
                torch.testing.assert_close(gpu_value.cpu(), cpu_value, atol=2e-7, rtol=2e-6)
                torch.testing.assert_close(gpu_grad.cpu(), cpu_grad, atol=2e-7, rtol=2e-6)
