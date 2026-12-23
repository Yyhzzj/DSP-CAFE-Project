"""Frozen matrix contracts plus a small real pilot; no formal updates."""
import csv
import json
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path

import torch

from experiments.C_image_fitting.generate_formal_matrix import generate, matrix
from scripts.image_gate import generate as jobs, validate_row
from scripts.gpu_worker import initial_hash
from scripts.pack_result import pack
from train import prepare
from training_config import load_config


class ImageRelease(unittest.TestCase):
    def test_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new"
            generate(path)
            with self.assertRaises(FileExistsError):
                generate(path)
            current = Path("configs/formal_2d_v1")
            self.assertEqual({p.name for p in current.iterdir()}, {p.name for p in path.iterdir()})
            for p in path.iterdir():
                self.assertEqual(p.read_text(), (current / p.name).read_text())
        cohort = jobs("a"*40)
        self.assertEqual(Counter(j["runner"] for j in cohort), {"he": 63, "cai": 63})
        blocks = {}
        for job, (row, cfg) in zip(cohort, matrix()):
            validate_row(job, cfg)
            key = row["image"], row["resolution"], row["seed"]
            blocks.setdefault(key, []).append((job, row))
            self.assertEqual(cfg["training"]["learning_rate"], .001)
            self.assertEqual(cfg["training"]["eta_min"], 1e-5)
            self.assertEqual(cfg["training"]["num_steps"], 6000)
            self.assertEqual(cfg["evaluation"]["frequency"]["boundaries"], [1/3, 2/3])
            if row["loss"] == "fft_weighted":
                self.assertEqual(cfg["loss"]["params"],
                                 dict(mix=.5, band_weights=dict(low=1, mid=1, high=2)))
        self.assertEqual(len(blocks), 18)
        for block in blocks.values():
            self.assertEqual(len(block), 7)
            self.assertEqual(len({j["runner"] for j, _ in block}), 1)
            triple = [(j, r) for j, r in block if r["model"] == "cafe_plus"]
            self.assertEqual(len(triple), 3)
            self.assertEqual(len({j["initial_state_sha256"] for j, _ in triple}), 1)
            self.assertEqual({r["loss"] for _, r in triple}, {"mse", "fft", "fft_weighted"})

    def test_closed_gate(self):
        from unittest.mock import patch
        from scripts.image_gate import audit, QUEUES, DATA
        with patch("scripts.image_gate.LOCK") as lock:
            lock.read_text.return_value = '{"approved":false}'
            for runner in QUEUES:
                with self.assertRaisesRegex(ValueError, "locked"):
                    audit(QUEUES[runner], DATA, runner, "cuda", False)
            with self.assertRaisesRegex(ValueError, "Wrong image"):
                audit(QUEUES["he"], DATA, "cai", "cuda", True)

    def test_reject(self):
        row, cfg = next(matrix())
        with self.assertRaises(ValueError):
            prepare(cfg)
        cfg["training"]["learning_rate"] = .02
        with self.assertRaises(ValueError):
            validate_row(dict(job_id=row["job_id"], config_path=row["config"]), cfg)

    def exercise(self, device):
        with tempfile.TemporaryDirectory() as tmp:
            hashes = set()
            for loss in ["mse", "fft", "fft_weighted", "mse"]:
                cfg = load_config(f"configs/pilot_v1/256_cafe_plus_{loss}.yaml")
                cfg["device"]["device"] = device
                cfg["training"].update(num_steps=2, log_interval=1, eta_min=1e-5)
                folder = Path(tmp) / (loss if loss != "mse" or not hashes else "repeat")
                cfg["output"]["root"] = str(folder)
                trainer, x, y = prepare(cfg)
                trainer.scheduler.T_max = 6000
                hashes.add(initial_hash(trainer.model))
                history = trainer.fit(x, y)
                self.assertNotIn(initial_hash(trainer.model), hashes)
                run = trainer.output_dir
                for label in ("best", "last"):
                    state = torch.load(run / (label + "_model.pth"), weights_only=True,
                                       map_location=device)
                    trainer.model.load_state_dict(state["model"])
                    measured, _ = trainer._measure(x, y)
                    self.assertAlmostEqual(measured["mse"], state["metrics"]["mse"], places=7)
                    self.assertEqual(state["scheduler"]["T_max"], 6000)
                if folder.name == "mse":
                    first = history[-1]["mse"]
                elif folder.name == "repeat":
                    self.assertAlmostEqual(first, history[-1]["mse"], places=7)
                summary = json.loads((run / "summary.json").read_text())
                job = dict(kind="pilot", job_id=folder.name, status="completed",
                           run_id=run.name, actual_commit=summary["git_commit"], data_id=summary["data_id"])
                (folder / "job.json").write_text(json.dumps(job))
                with zipfile.ZipFile(pack(run, folder, include_energy=True)) as z:
                    self.assertIsNone(z.testzip())
                    self.assertEqual(len(z.namelist()), 10)
                    data = z.read(f"pilot/{run.name}/band_energy.csv").decode()
                    self.assertEqual(len(list(csv.DictReader(data.splitlines()))), 9)
            self.assertEqual(len(hashes), 1)

    def test_cpu(self):
        self.exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.exercise("cuda")
