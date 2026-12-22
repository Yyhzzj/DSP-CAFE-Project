"""Exercise release gates without starting any formal optimizer updates."""
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts import formal_gate as gate, run_gpu_jobs as gpu
from scripts.check_data import DEFAULT
from scripts.collect_results import collect
from scripts.pack_result import pack
from train import prepare


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.job = gpu.read_jobs(gate.QUEUE)[0]
        self.cfg = gpu.config_for(self.job)

    def test_only_exact_queue(self):
        for args in [(gate.QUEUE, DEFAULT, "cai", "cuda"),
                     (gate.QUEUE, DEFAULT, "he", "cpu"),
                     (gate.QUEUE, gate.QUEUE, "he", "cuda"),
                     (gpu.QUEUE, DEFAULT, "he", "cuda")]:
            with self.assertRaises(ValueError):
                gate.verify_source(*args)

    def test_no_direct_formal(self):
        with self.assertRaises(ValueError):
            prepare(self.cfg)
        with self.assertRaises(ValueError):
            prepare(self.cfg, formal_job=self.job["job_id"])

    def test_row_and_tampering(self):
        gate.validate_row(self.job, self.cfg)
        for section, name, value in [
            ("experiment", "seed", 43), ("experiment", "task_type", "image"),
            ("training", "num_steps", 5), ("training", "learning_rate", 0.1),
            ("loss", "name", "fft"), ("device", "device", "cpu"),
            ("output", "save_checkpoint", False), ("data", "n", 512)]:
            altered = deepcopy(self.cfg)
            altered[section][name] = value
            with self.assertRaises(ValueError):
                gate.validate_row(self.job, altered)
        for k in ("runner", "job_id", "initial_state_sha256", "config_path"):
            with self.assertRaises(ValueError):
                gate.validate_row(dict(self.job, **{k: "wrong"}), self.cfg)

    def test_copy_denied_before_launch(self):
        with tempfile.TemporaryDirectory() as temp:
            alias = Path(temp) / "copy.csv"
            alias.write_bytes(gate.QUEUE.read_bytes())
            with patch.object(gpu, "launch") as launch, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    gpu.main(["--runner", "he", "--jobs", str(alias), "--dry-run"])
                launch.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_worker_before_first_update(self):
        # Use a synthetic in-memory running record. No fit, launch or output.
        job = self.job
        cfg = deepcopy(self.cfg)
        cfg["output"]["root"] = "results/gpu_jobs/he/" + job["job_id"] + "/abcdef123456"
        state = dict(job, status="running", actual_commit="head", kind="formal",
                     device="cuda", expected_initial_sha256=job["initial_state_sha256"],
                     config_key=gpu.signature(job, self.cfg, "cuda"))
        with patch.object(gate, "verify_source"), patch.object(gpu, "verify_version", return_value="head"), \
                patch.object(gate, "read_attempt", return_value=state):
            trainer, x, y = prepare(cfg, formal_job=job["job_id"])
            meta = gate.check_runtime(trainer, x, y)
            self.assertFalse(meta["amp"])
            self.assertTrue(meta["driver"])
            self.assertFalse(trainer.optimizer.state)
            state["config_key"] = "invalid"
            with self.assertRaises(ValueError):
                gate.validate_attempt(cfg, job["job_id"])

    def test_archive_refuses_incomplete(self):
        from scripts import archive_1d
        with patch.object(archive_1d, "history", return_value=[]):
            with self.assertRaisesRegex(ValueError, "one completed"):
                archive_1d.approved_rows()

    def test_formal_archive_layout_only(self):
        # Synthetic files test serialization. No training or experiment results.
        import yaml
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "formal" / "fixture"
            path.mkdir(parents=True)
            job = dict(self.job, run_id="fixture", kind="formal", actual_commit="fixture",
                       status="completed")
            row = dict(step=6000, mse=0.1)
            summary = dict(run_id="fixture", git_commit="fixture", completed_steps=6000,
                           status="completed", best=row, final=row)
            for file, obj in [(root/"job.json", job), (path/"summary.json", summary),
                              (path/"environment.json", {})]:
                file.write_text(json.dumps(obj), encoding="utf8")
            (path/"config.yaml").write_text(yaml.safe_dump(self.cfg), encoding="utf8")
            (path/"metrics.csv").write_text("step,mse\n6000,0.1\n", encoding="utf8")
            for label in ("best", "last"):
                (path/f"{label}_model.pth").write_bytes(b"fixture")
            self.assertEqual(list(collect([root]))[0]["kind"], "formal")
            with zipfile.ZipFile(pack(path, root)) as z:
                self.assertEqual(len(z.namelist()), 7)
                self.assertIsNone(z.testzip())
