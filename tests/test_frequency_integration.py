"""Opt-in frequency diagnostics through the public evaluation and training APIs."""

import csv
import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.E_frequency_analysis.e5_data_replay import E5_DATA_IDS
from experiments.E_frequency_analysis.smoke_frequency_trainer import make_config as make_e5_config
from metrics import evaluate
from metrics.frequency_metrics import BANDS, compute_frequency_metrics
from train import prepare
from trainer import Trainer
from training_config import load_config, validate_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class FrequencyIntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def config(self, name, device="cpu"):
        cfg = load_config(CONFIGS / f"smoke_{name}.yaml")
        cfg["device"]["device"] = device
        cfg["output"]["root"] = str(self.root)
        return cfg

    def check_e5_rejected(self, task):
        cfg = make_e5_config(task)
        data_id = E5_DATA_IDS[task]
        cfg["data"]["data_id"] = data_id
        validate_config(cfg)  # The dedicated E5 replay path shares this validator.
        with self.assertRaises(ValueError) as error:
            prepare(cfg)
        message = str(error.exception)
        self.assertIn(data_id, message)
        self.assertIn("experiments.E_frequency_analysis.smoke_frequency_trainer --replay", message)

    def test_public_prepare_rejects_e5_signal(self):
        self.check_e5_rejected("signal")

    def test_public_prepare_rejects_e5_image(self):
        self.check_e5_rejected("image")

    def test_legacy_and_null_skip_fft(self):
        with patch("torch.fft.fftn", side_effect=AssertionError("unexpected FFT")), \
                patch("metrics.frequency_metrics.compute_frequency_metrics") as compute:
            for explicit in (False, True):
                cfg = self.config("tiny")
                self.assertNotIn("frequency", cfg["evaluation"])
                if explicit:
                    cfg["evaluation"]["frequency"] = None
                trainer, x, y = prepare(cfg)
                history = trainer.fit(x, y)
                self.assertEqual(load_config(trainer.output_dir / "config.yaml"), cfg)
                for row in history:
                    self.assertNotIn("frequency_mse", row)
                    for band in BANDS:
                        self.assertIsNone(row[f"{band}_freq_error"])
            compute.assert_not_called()

    def test_invalid_frequency_blocks(self):
        for task, limit in (("signal", 64), ("image", 1)):
            cfg = self.config(f"frequency_{task}")
            valid = cfg["evaluation"]["frequency"]
            bad = [False, True, [], {}, {"boundaries": valid["boundaries"]},
                   {"relative_energy_tol": 0}, {**valid, "enabled": True},
                   {**valid, "sample_rate_hz": 128}, {**valid, "grid_shape": [1, 2]}]
            for v in (False, True, "0.1", None, math.nan, math.inf, -math.inf, -1, 1):
                bad.append({**valid, "relative_energy_tol": v})
            for v in (None, "12", [], [0.1], [0.1, 0.2, 0.3], [0, 0.2], [-1, 0.2],
                      [0.2, 0.2], [0.2, 0.1], [0.1, limit], [0.1, limit + 1],
                      [True, 2], [0.1, False], ["0.1", 0.2], [0.1, math.inf], [math.nan, 0.2]):
                bad.append({**valid, "boundaries": v})
            for block in bad:
                with self.subTest(task=task, block=block):
                    cfg["evaluation"]["frequency"] = block
                    with self.assertRaisesRegex(ValueError, "frequency"):
                        prepare(cfg)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_task_metadata_and_formal_gate(self):
        for task, key in (("signal", "sample_rate_hz"), ("image", "grid_shape")):
            cfg = self.config(f"frequency_{task}")
            wrong = deepcopy(cfg)
            del wrong["data"][key]
            with self.assertRaises(ValueError):
                validate_config(wrong)
            cfg["experiment"]["kind"] = "formal"
            with self.assertRaises(ValueError):
                validate_config(cfg)

    def test_public_signal_tracks_hz_and_tolerance(self):
        t = torch.arange(128).reshape(-1, 1) / 128
        target = torch.sin(2 * torch.pi * 8 * t) + 0.1 * torch.sin(2 * torch.pi * 18 * t)
        opts = {"boundaries": [10, 25], "relative_energy_tol": 0.02}
        result = evaluate(torch.zeros_like(target, requires_grad=True), target,
                          task_type="signal", sample_rate_hz=128, frequency=opts)
        self.assertAlmostEqual(result["low_mse_contribution"], 0.5, places=6)
        self.assertAlmostEqual(result["mid_mse_contribution"], 0.005, places=6)
        self.assertIsNone(result["mid_relative_energy_error"])
        self.assertEqual(result["low_relative_energy_error"], 1)
        self.assertFalse(any(torch.is_tensor(v) for v in result.values()))

    def test_no_extra_forward_or_training_change(self):
        cfg = self.config("frequency_image")
        trainer, x, y = prepare(cfg)
        modes = []
        trainer.model.register_forward_pre_hook(
            lambda model, inputs: modes.append((model.training, torch.is_grad_enabled())))
        history = trainer.fit(x, y)
        self.assertEqual(modes.count((False, False)), len(history))
        self.assertEqual(modes.count((True, True)), cfg["training"]["num_steps"])
        self.assertEqual(len(modes), len(history) + cfg["training"]["num_steps"])
        del cfg["evaluation"]["frequency"]
        baseline, x, y = prepare(cfg)
        other = baseline.fit(x, y)
        self.assertEqual([r["loss"] for r in history], [r["loss"] for r in other])
        for a, b in zip(trainer.model.parameters(), baseline.model.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def check_run(self, task, device):
        cfg = self.config(f"frequency_{task}", device)
        trainer, x, y = prepare(cfg)
        self.assertIs(type(trainer), Trainer)
        history = trainer.fit(x, y)
        path = trainer.output_dir
        self.assertEqual(load_config(path / "config.yaml"), cfg)
        self.assertFalse((path / "frequency_config.json").exists())
        summary = json.loads((path / "summary.json").read_text(), parse_constant=self.fail)
        convention = summary["frequency_convention"]
        self.assertEqual(convention["fft_norm"], "ortho")
        self.assertEqual(convention["boundary_unit"],
                         "Hz" if task == "signal" else "normalized_radial_frequency")
        with (path / "metrics.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(r["step"]) for r in rows], [0, 2, 4, 5])
        self.assertEqual(len(history), len(rows))
        for record, row in zip(history, rows):
            self.assertEqual(set(record) - {"exact_match"}, set(row))
            self.assertTrue(math.isclose(record["mse"], record["frequency_mse"], rel_tol=1e-6))
            total = sum(record[f"{b}_mse_contribution"] for b in BANDS)
            self.assertAlmostEqual(total, record["frequency_mse"], places=12)
            self.assertLess(record["parseval_error"], 1e-12)
            if task == "image":
                self.assertAlmostEqual(record["train_mse"] / 4, record["mse"], places=6)
        best = (min(history, key=lambda r: r["mse"]) if task == "signal"
                else max(history, key=lambda r: r["psnr"]))
        self.assertEqual(summary["best"], best)
        self.assertEqual(summary["final"], history[-1])
        for label, key in (("best", "best"), ("last", "final")):
            ck = torch.load(path / f"{label}_model.pth", weights_only=True, map_location=device)
            self.assertEqual(ck["metrics"], summary[key])
            trainer.model.load_state_dict(ck["model"])
            trainer.model.eval()
            with torch.no_grad():
                prediction = trainer.model(x)
            expected = compute_frequency_metrics(
                prediction, y, task_type=task, sample_rate_hz=cfg["data"].get("sample_rate_hz"),
                grid_shape=cfg["data"].get("grid_shape"), normalize=cfg["data"].get("normalize", False),
                **cfg["evaluation"]["frequency"])
            self.assertEqual(len(expected), 18)
            row = next(r for r in rows if int(r["step"]) == ck["step"])
            for field, value in expected.items():
                self.assertEqual(ck["metrics"][field], value)
                self.assertEqual(row[field], "" if value is None else str(value))

    def test_signal_cpu(self):
        self.check_run("signal", "cpu")

    def test_rectangular_rgb_cpu(self):
        self.check_run("image", "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_both_tasks(self):
        for task in ("signal", "image"):
            with self.subTest(task=task):
                self.check_run(task, "cuda")

    def test_empty_bands_exact_match_and_strict_json(self):
        cfg = self.config("frequency_image")
        cfg["data"]["grid_shape"] = [1, 1]
        trainer, x, y = prepare(cfg)
        with torch.no_grad():
            for p in trainer.model.parameters():
                p.zero_()
        history = trainer.fit(x, torch.zeros_like(y))
        path = trainer.output_dir
        summary = json.loads((path / "summary.json").read_text(), parse_constant=self.fail)
        self.assertEqual(summary["best"]["step"], 0)
        with (path / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            self.assertEqual(row["mid_freq_error"], "")
            self.assertEqual(row["high_relative_energy_error"], "")
            self.assertEqual(row["low_error_share"], "")
            self.assertEqual(float(row["high_mse_contribution"]), 0)
        self.assertEqual(history[-1]["psnr"], math.inf)
        for key in ("best", "final"):
            self.assertIsNone(summary[key]["mid_freq_error"])
            self.assertIsNone(summary[key]["low_error_share"])
            self.assertIsNone(summary[key]["psnr"])
            self.assertEqual(summary[key]["psnr_reason"], "mse_zero")

    def test_best_and_last_different_steps(self):
        cfg = self.config("frequency_image")
        cfg["training"].update(num_steps=1, optimizer="sgd", learning_rate=6.0,
                               scheduler=None, grad_clip=None)
        trainer, x, y = prepare(cfg)
        with torch.no_grad():
            for p in trainer.model.parameters():
                p.zero_()
        history = trainer.fit(x, torch.ones_like(y))
        self.assertLess(history[0]["frequency_mse"], history[-1]["frequency_mse"])
        for label, step in (("best", 0), ("last", 1)):
            ck = torch.load(trainer.output_dir / f"{label}_model.pth", weights_only=True)
            self.assertEqual(ck["step"], step)
            self.assertEqual(ck["metrics"], history[step])
