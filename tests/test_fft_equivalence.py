"""Verify the FFT training objective independently of the metric FFT."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from losses import build_loss, loss_inputs
from losses.fft_loss import FFTLoss
from metrics.frequency_metrics import make_1d_frequency_masks, make_2d_frequency_masks
from train import prepare
from training_config import load_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class FFTEquivalenceTests(unittest.TestCase):
    def test_uniform_loss_and_gradients_match_mse(self):
        cases = (
            ("signal", (13, 1), None),
            ("signal", (16, 1), None),
            ("image", (5 * 8, 3), (5, 8)),
            ("image", (6 * 7, 3), (6, 7)),
        )
        generator = torch.Generator().manual_seed(42)
        for layout, shape, grid in cases:
            for dtype in (torch.float32, torch.float64):
                with self.subTest(layout=layout, shape=shape, grid=grid, dtype=dtype):
                    prediction = torch.randn(shape, dtype=dtype, generator=generator,
                                             requires_grad=True)
                    target = torch.randn(shape, dtype=dtype, generator=generator,
                                         requires_grad=True)
                    mse = F.mse_loss(prediction, target)
                    mse_grad = torch.autograd.grad(mse, (prediction, target))
                    rtol, atol = ((2e-6, 2e-7) if dtype == torch.float32 else (1e-12, 1e-14))
                    unit_weight = torch.ones(grid or (shape[0],), dtype=dtype)
                    criteria = (build_loss("fft", {"input_layout": layout}),
                                FFTLoss(layout, weight=unit_weight))
                    for criterion in criteria:
                        inputs = loss_inputs(prediction, target, layout=layout, grid_shape=grid)
                        frequency_loss = criterion(*inputs)
                        torch.testing.assert_close(frequency_loss, mse, rtol=rtol, atol=atol)
                        fft_grad = torch.autograd.grad(frequency_loss, (prediction, target))
                        torch.testing.assert_close(fft_grad, mse_grad, rtol=rtol, atol=atol)

    def test_weighted_known_frequencies(self):
        stripe = torch.tensor([1.0, -1.0], dtype=torch.float64).repeat(4)
        _, signal_masks = make_1d_frequency_masks(8, 16.0, boundaries_hz=(2.0, 5.0))
        _, image_masks = make_2d_frequency_masks((5, 8), boundaries=(1/3, 2/3))
        cases = (
            ("signal", stripe.reshape(1, 1, 8), signal_masks),
            ("image", stripe.expand(2, 3, 5, 8), image_masks),
        )
        weights = {"low": 1.0, "mid": 2.0, "high": 4.0}
        for layout, high, masks in cases:
            with self.subTest(layout=layout):
                raw = sum(mask.to(torch.float64) * weights[band] for band, mask in masks.items())
                criterion = FFTLoss(layout, weight=raw, mix=0.5)
                torch.testing.assert_close(criterion.weight.mean(), raw.new_tensor(1.0))
                low = torch.ones_like(high)
                for residual, band in ((low, "low"), (high, "high")):
                    prediction = residual.clone().requires_grad_()
                    scale = 0.5 + 0.5 * weights[band] / raw.mean()
                    loss = criterion(prediction, torch.zeros_like(prediction))
                    torch.testing.assert_close(loss, scale)
                    gradient, = torch.autograd.grad(loss, prediction)
                    torch.testing.assert_close(gradient, 2 * scale * residual / residual.numel())

    def test_zero_mix_matches_mse_with_nonuniform_weights(self):
        prediction = torch.arange(8, dtype=torch.float32).reshape(1, 1, -1)
        target = torch.zeros_like(prediction)
        criterion = FFTLoss("signal", weight=torch.arange(8, dtype=torch.float32), mix=0)
        torch.testing.assert_close(criterion(prediction, target), F.mse_loss(prediction, target))

    def test_invalid_inputs_and_weights_are_rejected(self):
        for bad_weight in ([0., 0.], [1., -1.], [1., float("nan")], [1., float("inf")]):
            with self.subTest(weight=bad_weight):
                with self.assertRaisesRegex(ValueError, "finite, nonnegative"):
                    FFTLoss("signal", weight=torch.tensor(bad_weight))
        criterion = FFTLoss("signal", weight=torch.ones(2))
        with self.assertRaisesRegex(ValueError, "identical shapes"):
            criterion(torch.ones(1, 1, 2), torch.ones(1, 1, 1))
        with self.assertRaisesRegex(ValueError, "frequency grid"):
            criterion(torch.ones(1, 1, 3), torch.ones(1, 1, 3))
        with self.assertRaisesRegex(ValueError, "input_layout"):
            build_loss("fft", {})

    def test_registered_fft_runs_on_both_public_training_paths(self):
        for task in ("signal", "image"):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as temp:
                cfg = load_config(CONFIGS / f"smoke_frequency_{task}.yaml")
                cfg["device"]["device"] = "cpu"
                cfg["output"]["root"] = temp
                cfg["training"]["num_steps"] = 2
                baseline, coords, target = prepare(cfg)
                baseline_history = baseline.fit(coords, target)

                cfg["loss"] = {"name": "fft", "params": {"input_layout": task}}
                trainer, coords, target = prepare(cfg)
                history = trainer.fit(coords, target)
                self.assertIsInstance(trainer.criterion, FFTLoss)
                self.assertEqual(history[-1]["step"], 2)
                self.assertEqual(load_config(trainer.output_dir / "config.yaml"), cfg)
                for expected, actual in zip(baseline_history, history):
                    self.assertAlmostEqual(actual["loss"], actual["train_mse"], places=6)
                    self.assertAlmostEqual(expected["train_mse"], actual["train_mse"], places=6)
                    self.assertIn("high_freq_error", actual)

                cfg["loss"]["params"]["input_layout"] = "signal" if task == "image" else "image"
                with self.assertRaisesRegex(ValueError, "match experiment.task_type"):
                    prepare(cfg)
