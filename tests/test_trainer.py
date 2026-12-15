"""Real full-grid training tests with isolated, automatically cleaned run directories."""

import csv
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from train import prepare
from trainer import evaluate
from training_config import load_config, resolve_device, seed_everything

ROOT = Path(__file__).resolve().parents[1]


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = load_config(ROOT / "configs/smoke_tiny.yaml")
        self.cfg["experiment"]["output_dir"] = str(self.root)
        self.cfg["device"]["device"] = "cpu"

    def test_invalid_config(self):
        for section, field, invalid in [
            ("training", "num_steps", 0), ("training", "log_interval", True),
            ("training", "learning_rate", float("nan")), ("training", "grad_clip", -1),
            ("training", "optimizer", "unknown"), ("training", "scheduler", "unsupported"),
            ("model", "output_dim", 1), ("data", "grid_shape", [1, -1]),
            ("experiment", "kind", "formal"), ("experiment", "seed", -1),
            ("device", "device", "tpu"), ("data", "normalize", "yes"),
        ]:
            with self.subTest(field=field), patch.dict(self.cfg[section], {field: invalid}):
                with self.assertRaises(ValueError):
                    prepare(self.cfg)
        bad = self.root / "invalid.yaml"
        bad.write_text("experiment: {}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_config(bad)

    def test_device_policy(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device("auto").type, "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                resolve_device("cuda")
        self.assertEqual(resolve_device("auto").type, "cuda" if torch.cuda.is_available() else "cpu")

    def test_seeds(self):
        def draw():
            seed_everything(123)
            return random.random(), np.random.random(), torch.rand(1).item()

        self.assertEqual(draw(), draw())
        a, x, y = prepare(self.cfg)
        a.fit(x, y)
        b, x, y = prepare(self.cfg)
        b.fit(x, y)
        self.assertNotEqual(a.output_dir, b.output_dir)
        for p, q in zip(a.model.parameters(), b.model.parameters()):
            torch.testing.assert_close(p, q, atol=0, rtol=0)

    def test_metrics(self):
        y = torch.zeros(2, 3)
        p = torch.ones_like(y)
        metrics = evaluate(p, y, task_type="image", normalize=True)
        self.assertEqual(metrics["train_mse"], 1)
        self.assertEqual(metrics["mse"], 0.25)
        self.assertAlmostEqual(metrics["psnr"], 10 * math.log10(4), places=5)
        self.assertEqual(evaluate(p * 2, y, task_type="image")["mse"], 4)
        self.assertEqual(evaluate(y, y, task_type="image")["psnr"], math.inf)
        signal = evaluate(p[:, :1], y[:, :1], task_type="signal", reference_peak=2)
        self.assertAlmostEqual(signal["psnr"], 10 * math.log10(4))
        with self.assertRaises(ValueError):
            evaluate(p[:, :1], y, task_type="image")

    def test_one_update_and_clipping(self):
        self.cfg["training"].update(num_steps=1, optimizer="sgd", scheduler=None,
                                    learning_rate=0.1, grad_clip=0.01)
        trainer, x, y = prepare(self.cfg)
        before = [p.detach().clone() for p in trainer.model.parameters()]
        history = trainer.fit(x, y)
        self.assertEqual([r["step"] for r in history], [0, 1])
        changes = [p.detach() - old for p, old in zip(trainer.model.parameters(), before)]
        norm = torch.cat([delta.flatten() for delta in changes]).norm().item()
        self.assertAlmostEqual(norm, 0.1 * 0.01, places=6)

    def test_exact_match(self):
        self.cfg["training"].update(num_steps=1, optimizer="sgd", scheduler=None, grad_clip=None)
        trainer, x, _ = prepare(self.cfg)
        with torch.no_grad():
            for param in trainer.model.parameters():
                param.zero_()
        # Exact initial prediction. Zero gradients keep the tie at step zero.
        history = trainer.fit(x, torch.zeros(len(x), 3))
        self.assertEqual([r["step"] for r in history], [0, 1])
        metrics = json.loads((trainer.output_dir / "metrics.json").read_text())
        self.assertIsNone(metrics["final"]["psnr"])
        self.assertTrue(metrics["final"]["exact_match"])
        self.assertEqual(metrics["best"]["step"], 0)

    def test_best_weights_survive_a_worse_final_update(self):
        # A deliberately oversized SGD step moves just the output bias past the target.
        self.cfg["training"].update(num_steps=1, optimizer="sgd", scheduler=None,
                                    learning_rate=6.0, grad_clip=None)
        trainer, x, _ = prepare(self.cfg)
        with torch.no_grad():
            for param in trainer.model.parameters():
                param.zero_()
        history = trainer.fit(x, torch.ones(len(x), 3))
        self.assertGreater(history[0]["psnr"], history[1]["psnr"])
        for name, expected_step in [("best", 0), ("last", 1)]:
            saved = torch.load(trainer.output_dir / f"{name}_model.pth", weights_only=True)
            self.assertEqual(saved["step"], expected_step)
            trainer.model.load_state_dict(saved["model"])
            error = nn.functional.mse_loss(trainer.model(x), torch.ones(len(x), 3))
            self.assertEqual(error.item(), history[expected_step]["train_mse"])

    def test_signal(self):
        self.cfg["experiment"]["task_type"] = "signal"
        self.cfg["data"] = {"n": 13, "sample_rate_hz": 16}
        self.cfg["model"].update(input_dim=1, output_dim=1)
        trainer, x, y = prepare(self.cfg)
        history = trainer.fit(x, y)
        self.assertTrue(all(r["psnr"] is None and r["psnr_reason"] == "no_reference_peak"
                            for r in history))
        metrics = json.loads((trainer.output_dir / "metrics.json").read_text())
        self.assertEqual(metrics["best"]["mse"], min(r["mse"] for r in history))

    def test_reject_shuffled_and_broadcast(self):
        trainer, x, y = prepare(self.cfg)
        with self.assertRaises(ValueError):
            trainer.fit(x.flip(0), y.flip(0))
        with self.assertRaises(ValueError):
            trainer.fit(x, y[:, :1])
        with self.assertRaises(ValueError):
            trainer.fit(x, y * 2)

    def test_interrupted_run(self):
        self.cfg["training"]["log_interval"] = 1
        trainer, x, y = prepare(self.cfg)

        def interrupt(module, inputs):
            if module.training and trainer.scheduler.last_epoch == 1:
                raise KeyboardInterrupt()

        trainer.model.register_forward_pre_hook(interrupt)
        with self.assertRaises(KeyboardInterrupt):
            trainer.fit(x, y)
        path = trainer.output_dir
        result = json.loads((path / "metrics.json").read_text())
        self.assertEqual((result["status"], result["completed_steps"]), ("interrupted", 1))
        self.assertTrue((path / "best_model.pth").is_file())
        self.assertFalse((path / "last_model.pth").exists())
        with (path / "history.csv").open() as stream:
            self.assertEqual([r["step"] for r in csv.DictReader(stream)], ["0", "1"])

    def test_nonfinite_loss(self):
        trainer, x, y = prepare(self.cfg)

        def corrupt(module, inputs, output):
            return output * float("nan") if module.training else output

        trainer.model.register_forward_hook(corrupt)
        with self.assertRaises(FloatingPointError):
            trainer.fit(x, y)
        result = json.loads((trainer.output_dir / "metrics.json").read_text())
        self.assertEqual((result["status"], result["completed_steps"]), ("failed", 0))

    def check_end_to_end(self, device):
        self.cfg["device"]["device"] = device
        trainer, x, y = prepare(self.cfg)
        before = [p.detach().clone() for p in trainer.model.parameters() if p.requires_grad]
        self.assertEqual(x.shape, (96, 2))
        self.assertEqual(y.shape, (96, 3))
        self.assertEqual(x.device.type, device)
        history = trainer.fit(x, y)
        self.assertEqual([r["step"] for r in history], [0, 2, 4, 5])
        self.assertTrue(all(math.isfinite(r["train_mse"]) for r in history))
        params = [p for p in trainer.model.parameters() if p.requires_grad]
        self.assertTrue(any(not torch.equal(p, q) for p, q in zip(before, params)))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params))
        self.assertEqual(trainer.scheduler.last_epoch, 5)
        self.assertEqual(trainer.optimizer.param_groups[0]["lr"], 0)
        self.assertAlmostEqual(history[1]["learning_rate"],
                               self.cfg["training"]["learning_rate"] * (1 + math.cos(math.pi / 5)) / 2)
        path = trainer.output_dir
        snapshot = load_config(path / "config.yaml")
        self.assertEqual(snapshot, self.cfg)
        env = json.loads((path / "environment.json").read_text())
        self.assertEqual(torch.device(env["device"]).type, device)
        result = json.loads((path / "metrics.json").read_text())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final"], history[-1])
        self.assertEqual(result["best"], max(history, key=lambda row: row["psnr"]))
        with (path / "history.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(r["step"]) for r in rows], [0, 2, 4, 5])
        elapsed = [float(r["elapsed_time"]) for r in rows]
        self.assertEqual(elapsed, sorted(elapsed))
        self.assertGreater(elapsed[-1], 0)

        for file, key in [("last_model.pth", "final"), ("best_model.pth", "best")]:
            saved = torch.load(path / file, map_location="cpu", weights_only=True)
            self.assertEqual(saved["step"], result[key]["step"])
            self.assertEqual(saved["seed"], self.cfg["experiment"]["seed"])
            other, _, _ = prepare(snapshot)
            other.model.load_state_dict(saved["model"])
            other.optimizer.load_state_dict(saved["optimizer"])
            other.scheduler.load_state_dict(saved["scheduler"])
            self.assertEqual(other.scheduler.last_epoch, saved["step"])
            other.model.eval()
            with torch.no_grad():
                pred = other.model(x)
                self.assertEqual(pred.shape, y.shape)
                if key == "final":
                    torch.testing.assert_close(pred, trainer.model(x), atol=0, rtol=0)
                self.assertEqual(nn.functional.mse_loss(pred, y).item(), result[key]["train_mse"])
        print(f"PASS {self.cfg['model']['name']} {device} updates=5 "
              f"train_mse={history[0]['train_mse']:.8f}->{history[-1]['train_mse']:.8f} "
              f"mse={history[-1]['mse']:.8f} psnr={history[-1]['psnr']:.5f} "
              f"best_step={result['best']['step']} reload=exact")

    def test_tiny_cpu(self):
        self.check_end_to_end("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_tiny_cuda(self):
        self.check_end_to_end("cuda")

    def check_official(self, device):
        self.cfg = load_config(ROOT / "configs/smoke_cafe.yaml")
        self.cfg["experiment"]["output_dir"] = str(self.root)
        self.cfg["device"]["device"] = device
        trainer, x, _ = prepare(self.cfg)
        self.assertEqual(type(trainer.model.network).__name__, "CAFE_Net")
        self.assertEqual(trainer.model(x[:1]).shape, (1, 3))
        self.assertEqual(sum(p.numel() for p in trainer.model.parameters() if p.requires_grad), 224439)
        self.check_end_to_end(device)

    def test_official_cpu(self):
        self.check_official("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_official_cuda(self):
        self.check_official("cuda")


if __name__ == "__main__":
    unittest.main()
