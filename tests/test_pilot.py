"""Candidate cohort checks. No assigned GPU job is executed by these tests."""

import csv
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from signal_data import make_1d_signal
from train import prepare
from scripts import run_gpu_jobs as gpu
from scripts.check_data import ROOT, load_manifest, validate_data
from scripts.collect_results import collect
from scripts.pack_result import pack
from training_config import load_config, validate_config


CONFIGS = ROOT / "configs/pilot_v1"


class PilotTests(unittest.TestCase):
    def test_signal_plans_match_owner_module(self):
        for group in ("low", "mix"):
            paths = list(CONFIGS.glob(f"{group}_*.yaml"))
            self.assertEqual(len(paths), 5)
            for path in paths:
                cfg = load_config(path)
                self.assertIsNone(cfg["training"]["scheduler"])
                self.assertEqual(cfg["loss"]["name"], "mse")
                cfg["device"]["device"] = "cpu"
                _, x, y = prepare(cfg)
                x_ref, y_ref = make_1d_signal(**cfg["data"])
                self.assertTrue(torch.equal(x, x_ref) and torch.equal(y, y_ref))
                key = cfg["data"]["data_id"]
                validate_data(dict(data_id=key, data_sha256=""), cfg, load_manifest())

    def test_closed_scope(self):
        base = load_config(CONFIGS / "mix_cafe_plus_mse.yaml")
        for section, key, value in [
            ("experiment", "kind", "formal"), ("experiment", "kind", "smoke"),
            ("data", "data_id", "mix"), ("data", "n", 128),
            ("training", "num_steps", 501), ("output", "save_checkpoint", False),
            ("evaluation", "frequency", None),
        ]:
            cfg = deepcopy(base)
            cfg[section][key] = value
            with self.assertRaises(ValueError):
                validate_config(cfg)

    def test_cohorts(self):
        manifest = load_manifest()
        for group in ("256", "512"):
            configs = [load_config(p) for p in CONFIGS.glob(f"{group}_*.yaml")]
            self.assertEqual(len(configs), 7)
            self.assertEqual(len({c["model"]["name"] for c in configs}), 5)
            paired = []
            for cfg in configs:
                key = cfg["data"]["data_id"]
                validate_data(dict(data_id=key, data_sha256=manifest[key]["sha256"]), cfg, manifest)
                if cfg["model"]["name"] == "cafe_plus":
                    paired.append(cfg)
            self.assertEqual({c["loss"]["name"] for c in paired}, {"mse", "fft", "fft_weighted"})
            for cfg in paired[1:]:
                self.assertEqual({**cfg, "loss": None}, {**paired[0], "loss": None})

    def test_pilot_worker_archive_and_collection(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "results") as tmp:
            root = Path(tmp)
            job = dict.fromkeys(gpu.FIELDS, "")
            job.update(job_id="test_pilot", owner="test", runner="cai", priority="1",
                       config_path="configs/pilot_v1/256_mlp_mse.yaml", data_id="p1_upstream04",
                       data_sha256=load_manifest()["p1_upstream04"]["sha256"],
                       git_commit=gpu.git("rev-parse", "HEAD"), status="pending")
            path = root / "queue.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=gpu.FIELDS)
                writer.writeheader()
                writer.writerow(job)
            cfg = load_config(ROOT / job["config_path"])
            cfg["training"]["num_steps"] = 1
            with patch.object(gpu, "RESULTS", root / "runs"), patch.object(
                    gpu, "verify_version", return_value=job["git_commit"]), patch.object(
                    gpu, "config_for", return_value=cfg):
                self.assertEqual(gpu.main(["--jobs", str(path), "--runner", "cai", "--device", "cpu"]), 0)
            row, = collect([root / "runs"])
            self.assertEqual(row["kind"], "pilot")
            self.assertIsNone(row["peak_allocated_bytes"])
            self.assertEqual(row["completed_steps"], 1)
            self.assertTrue(pack(ROOT / row["result_path"], root).is_file())
