"""Stage-five contracts for contributors. Use temporary complete smoke runs."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import torch
from torch import nn

from losses import build_loss, loss_inputs
from metrics import evaluate
from models import build_model, MODEL_REGISTRY
from train import prepare
from trainer import save_images
from training_config import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


class HandoffTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = load_config(ROOT / "configs/smoke_tiny.yaml")
        self.cfg["device"]["device"] = "cpu"
        self.cfg["output"]["root"] = str(self.root)
        self.cfg["training"]["num_steps"] = 1
        self.cfg["data"]["grid_shape"] = [3, 4]

    def test_shared_schema_and_registry(self):
        for filename in ("smoke_tiny.yaml", "smoke_cafe.yaml"):
            cfg = load_config(ROOT / "configs" / filename)
            self.assertEqual(set(cfg), {"experiment", "model", "data", "training",
                                       "loss", "evaluation", "output", "device"})
            spec = cfg["model"]
            self.assertIn(spec["name"], MODEL_REGISTRY)
            net = build_model(spec["name"], spec["params"], 2, 3)
            self.assertEqual(net(torch.zeros(1, 2)).shape, (1, 3))
        self.assertIsInstance(build_loss(**self.cfg["loss"]), nn.MSELoss)
        with self.assertRaisesRegex(ValueError, "Unregistered model"):
            build_model("typo", {}, 2, 3)
        with self.assertRaisesRegex(ValueError, "Unregistered loss"):
            build_loss("fft", {})

    def test_reject_unavailable_choices(self):
        for section, key, bad, message in [
            ("model", "name", "official_cafe_net", "Unregistered model"),
            ("loss", "name", "fft", "Unregistered loss"),
            ("loss", "params", {"weight": 1}, "empty params"),
            ("evaluation", "metrics", ["mse", "psnr", "low_freq_error"], "Unregistered metric"),
            ("evaluation", "reference_peak", 2, "unit peak"),
            ("output", "save_images", "false", "boolean"),
            ("data", "data_id", "../image", "data_id"),
        ]:
            with self.subTest(section=section, key=key):
                old = self.cfg[section][key]
                self.cfg[section][key] = bad
                with self.assertRaisesRegex(ValueError, message):
                    validate_config(self.cfg)
                self.cfg[section][key] = old

    def test_loss_layouts_preserve_gradients(self):
        for layout, grid, expected in [("image", (3, 4), (1, 3, 3, 4)),
                                       ("signal", None, (1, 1, 12))]:
            x = torch.ones(12, expected[1], requires_grad=True)
            a, b = loss_inputs(x, torch.zeros_like(x), layout=layout, grid_shape=grid)
            self.assertEqual(a.shape, expected)
            self.assertEqual(b.shape, expected)
            a.sum().backward()
            torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_display_clipping_does_not_change_metrics(self):
        prediction = torch.tensor([[3., 0., -1.], [-1., 1., 0.]])
        target = torch.tensor([[1., -1., 1.], [-1., 1., 0.]])
        initial = prediction.clone()
        save_images(self.root, prediction, target, {"normalize": True, "grid_shape": [1, 2]})
        torch.testing.assert_close(prediction, initial)
        result = evaluate(prediction, target, normalize=True)
        self.assertAlmostEqual(result["mse"], 2.25 / 6)
        with Image.open(self.root / "reconstruction.png") as image:
            self.assertEqual(image.getpixel((0, 0)), (255, 128, 0))
        with Image.open(self.root / "residual.png") as image:
            self.assertEqual(image.getpixel((0, 0)), (255, 128, 255))
            self.assertEqual(image.getpixel((1, 0)), (0, 0, 0))

    def test_output_contract_and_last_checkpoint(self):
        paths = []
        for _ in range(2):
            trainer, x, y = prepare(self.cfg)
            trainer.fit(x, y)
            paths.append(trainer.output_dir)
        self.assertNotEqual(*paths)
        path = paths[0]
        self.assertEqual(path.parent, self.root / "smoke")
        self.assertIn("image_tiny_mlp_synthetic_rgb_mse_s42", path.name)
        self.assertEqual({p.name for p in path.iterdir()}, {
            "config.yaml", "metrics.csv", "summary.json", "environment.json",
            "best_model.pth", "last_model.pth", "reconstruction.png", "residual.png",
        })
        summary = json.loads((path / "summary.json").read_text())
        self.assertEqual(summary["run_id"], path.name)
        self.assertEqual(summary["completed_steps"], 1)
        self.assertEqual(summary["trainable_parameters"], 99)
        for key in ("git_clean", "git_commit", "cafe_commit", "elapsed_time", "best", "final"):
            self.assertIn(key, summary)
        with (path / "metrics.csv").open() as stream:
            row = list(csv.DictReader(stream))[-1]
        self.assertEqual(float(row["loss"]), summary["final"]["train_mse"])
        for key in ("low_freq_error", "mid_freq_error", "high_freq_error"):
            self.assertIsNone(summary["final"][key])
            self.assertEqual(row[key], "")
        state = torch.load(path / "last_model.pth", weights_only=True)
        trainer.model.load_state_dict(state["model"])
        pred = trainer.model(x).detach()
        for name, values in [("reconstruction", pred / 2 + 0.5), ("residual", (pred - y).abs() / 2)]:
            with Image.open(path / f"{name}.png") as image:
                self.assertEqual((image.mode, image.size), ("RGB", (4, 3)))
                for k, color in enumerate(values):
                    expected = tuple((color.clamp(0, 1) * 255).round().int().tolist())
                    self.assertEqual(image.getpixel((k % 4, k // 4)), expected)

    def test_objective_is_independent_of_train_mse(self):
        trainer, x, y = prepare(self.cfg)
        # A test double proves logging uses criterion without registering another loss.
        trainer.criterion = nn.MSELoss(reduction="sum")
        first = trainer.fit(x, y)[0]
        self.assertAlmostEqual(first["loss"], first["train_mse"] * y.numel(), places=5)

    def test_error_preserves_config_and_progress(self):
        trainer, x, y = prepare(self.cfg)
        with self.assertRaises(ValueError):
            trainer.fit(x.flip(0), y)
        summary = json.loads((trainer.output_dir / "summary.json").read_text())
        self.assertEqual(summary["error"], "ValueError")
        self.assertIn("grid", summary["message"])
        self.assertEqual(summary["completed_steps"], 0)
        self.assertEqual(load_config(trainer.output_dir / "config.yaml"), self.cfg)
        self.assertIsNone(summary["final"])
