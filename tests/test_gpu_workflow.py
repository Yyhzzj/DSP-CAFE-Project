"""GPU workflow contracts. Subprocess tests use temporary local results and real training."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from metrics import evaluate
from scripts import check_data as data
from scripts import run_gpu_jobs as gpu
from scripts import collect_results as reports
from scripts.collect_results import collect
from scripts.gpu_worker import initial_hash
from scripts.pack_result import pack


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=data.ROOT / "results")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.jobs = self.root / "jobs.csv"
        self.out = self.root / "out"
        self.job = dict.fromkeys(gpu.FIELDS, "")
        self.job.update(job_id="test1", owner="test", runner="cai", priority="1",
                        status="pending", git_commit=gpu.git("rev-parse", "HEAD"),
                        data_id="sine_1hz", config_path="configs/smoke_frequency_signal.yaml")
        self.enterContext(patch.object(gpu, "RESULTS", self.out))

    def batch(self, rows, *args, device="cpu", expected=0):
        write_csv(self.jobs, gpu.FIELDS, rows)
        before = self.jobs.read_bytes()
        stream = io.StringIO()
        # Do not require a clean checkout for tests of batch behavior.
        with patch.object(gpu, "verify_version", return_value=self.job["git_commit"]), \
                redirect_stdout(stream), redirect_stderr(stream):
            code = gpu.main(["--jobs", str(self.jobs), "--runner", "cai", "--device", device, *args])
        self.assertEqual(self.jobs.read_bytes(), before)
        self.assertEqual(code, expected, stream.getvalue())
        return stream.getvalue()

    def test_invalid_jobs(self):
        for field, value in (("runner", "other"), ("owner", ""), ("priority", "1.5"),
                             ("status", "done"), ("git_commit", "HEAD"), ("data_sha256", "abc"),
                             ("job_id", "../../bad"), ("config_path", "bad.txt"),
                             ("initial_state_sha256", "1")):
            with self.subTest(field=field):
                write_csv(self.jobs, gpu.FIELDS, [{**self.job, field: value}])
                with self.assertRaises(ValueError):
                    gpu.read_jobs(self.jobs)
        write_csv(self.jobs, gpu.FIELDS, [self.job, self.job])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            gpu.read_jobs(self.jobs)
        self.jobs.write_text("job_id,runner\nbad,cai\n")
        with self.assertRaises(ValueError):
            gpu.read_jobs(self.jobs)

    def test_portable_paths(self):
        self.assertEqual(data.relative(r"configs\smoke_tiny.yaml"), Path("configs/smoke_tiny.yaml"))
        for path in (r"C:\personal\data", r"..\data", "/tmp/image", r"\\share\x", "con.txt", "D:x"):
            with self.assertRaises(ValueError):
                data.relative(path)

    def test_dry_run_filters_priority_and_duplicates(self):
        first = dict(self.job, job_id="first", config_path=r"configs\smoke_frequency_signal.yaml")
        rows = [dict(self.job, priority="10"), first, dict(self.job, job_id="other", runner="he"),
                dict(self.job, job_id="finished", status="completed")]
        out = self.batch(rows, "--dry-run")
        plans = [s.split()[2] for s in out.splitlines() if s.startswith("PLAN")]
        self.assertEqual(plans, ["first", "test1"])
        self.assertIn("duplicate config", out)
        self.assertNotIn("PLAN 10", self.batch(rows, "--dry-run", "--job-id", "first"))
        self.assertFalse(self.out.exists())

    def test_superseded_assignment_never_retried(self):
        retired = dict(self.job, status="superseded")
        out = self.batch([retired], "--retry-failed", "--dry-run")
        self.assertIn("SKIP test1 superseded", out)
        self.assertNotIn("PLAN", out)

    def test_invalid_commit_rejected(self):
        with self.assertRaises(ValueError):
            gpu.verify_version("0" * 40, self.job["config_path"])

    def test_pair_runner_and_scientific_settings(self):
        job = dict(self.job, pair_group="pair")
        other = dict(job, job_id="test2", runner="he")
        write_csv(self.jobs, gpu.FIELDS, [job, other])
        with self.assertRaisesRegex(ValueError, "single runner"):
            gpu.read_jobs(self.jobs)
        other.update(runner="cai", config_path="configs/smoke_tiny.yaml", data_id="synthetic_rgb")
        self.assertIn("paired settings differ", self.batch([job, other], "--dry-run", expected=1))
        cfg = gpu.config_for(job)
        key = gpu.signature(job, cfg, "cuda", paired=True)
        changed = deepcopy(cfg)
        changed["loss"] = {"name": "future", "params": {"example": 1}}
        self.assertEqual(key, gpu.signature(job, changed, "cuda", paired=True))
        for section, field in (("experiment", "seed"), ("training", "log_interval"),
                               ("model", "params"), ("data", "n"), ("evaluation", "frequency")):
            changed = deepcopy(cfg)
            changed[section][field] = None
            self.assertNotEqual(key, gpu.signature(job, changed, "cuda", paired=True))

    def test_initial_hash_includes_buffers_and_frozen_parameters(self):
        model = nn.Linear(2, 1)
        model.register_buffer("B", torch.randn(2, 3))
        model.bias.requires_grad_(False)
        self.assertEqual(initial_hash(model), initial_hash(deepcopy(model)))
        for tensor in (model.B, model.bias, model.weight.detach()):
            before = initial_hash(model)
            tensor.add_(1)
            self.assertNotEqual(initial_hash(model), before)

    def test_external_data_checks(self):
        path = self.root / "sample.bin"
        manifest = self.root / "manifest.csv"
        sha = hashlib.sha256(b"abc").hexdigest()
        row = dict(data_id="test", path=path.name, size_bytes="3", sha256=sha, source="fixture",
                   license="test only", generator="", parameters="")
        write_csv(manifest, data.FIELDS, [row, row])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            data.load_manifest(manifest)
        write_csv(manifest, data.FIELDS, [row])
        entries = data.load_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "Missing"):
            data.check_entry(row, self.root)
        for content, error in [(b"x", "size"), (b"abd", "SHA256")]:
            path.write_bytes(content)
            with self.assertRaisesRegex(ValueError, error):
                data.check_entry(row, self.root)
        path.write_bytes(b"abc")
        cfg = {"data": {"data_id": "test", "data_path": path.name}}
        data.validate_data(dict(data_id="test", data_sha256=sha), cfg, entries, self.root)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            data.validate_data(dict(data_id="test", data_sha256=""), cfg, entries, self.root)

    def test_synthetic_recipe_must_match(self):
        cfg = gpu.config_for(self.job)
        cfg["data"]["n"] += 1
        with self.assertRaisesRegex(ValueError, "parameters"):
            data.validate_data(self.job, cfg, data.load_manifest())

    def save_attempt(self, **changes):
        record = dict(self.job, status="completed", initial_state_sha256="a" * 64,
                      expected_initial_sha256="", run_id="test_run")
        record.update(changes)
        path = self.out / "cai/test1/attempt"
        path.mkdir(parents=True, exist_ok=True)
        (path / "job.json").write_text(json.dumps(record), encoding="utf-8")

    def test_history_data_digest_checked_before_skip_and_retry(self):
        current = dict(self.job, data_sha256="b" * 64)
        for status in ("completed", "failed", "running"):
            self.save_attempt(status=status, data_sha256="a" * 64)
            with self.subTest(status=status), self.assertRaises(SystemExit) as error:
                self.batch([current], "--dry-run", "--retry-failed")
            self.assertEqual(error.exception.code, 2)

    def test_completed_hash_must_match_actual_even_when_skipping(self):
        self.save_attempt()
        matching = dict(self.job, initial_state_sha256="a" * 64)
        self.assertIn("SKIP", self.batch([matching], "--dry-run"))
        self.assertIn("SKIP", self.batch([self.job], "--dry-run"))
        with self.assertRaises(SystemExit):
            self.batch([dict(self.job, initial_state_sha256="b" * 64)], "--dry-run")
        self.save_attempt(initial_state_sha256="")
        with self.assertRaises(SystemExit):
            self.batch([matching], "--dry-run")

    def test_inconsistent_recorded_expectation_blocks_reuse(self):
        self.save_attempt(expected_initial_sha256="b" * 64)
        with self.assertRaises(SystemExit):
            self.batch([self.job], "--dry-run")

    def test_prior_pair_checks_data_and_initial_hash(self):
        job = dict(self.job, job_id="new", pair_group="g", initial_state_sha256="a" * 64)
        key = gpu.signature(job, gpu.config_for(job), "cpu", paired=True)
        self.save_attempt(pair_group="g", pair_key=key, config_key="other", loss="mse",
                          data_sha256="b" * 64)
        self.assertIn("data_sha256", self.batch([job], "--dry-run", expected=1))
        self.save_attempt(pair_group="g", pair_key=key, config_key="other", loss="mse",
                          initial_state_sha256="b" * 64)
        self.assertIn("Conflicting", self.batch([job], "--dry-run", expected=1))

    def test_wrong_initial_hash_is_not_a_reuse_candidate(self):
        job = dict(self.job, job_id="repeat", initial_state_sha256="b" * 64)
        spec = gpu.config_for(job)
        self.save_attempt(config_key=gpu.signature(job, spec, "cpu"),
                          pair_key=gpu.signature(job, spec, "cpu", paired=True), loss="mse")
        old = dict(self.job, status="completed", initial_state_sha256="a" * 64)
        out = self.batch([job, old], "--dry-run")
        self.assertIn("PLAN", out)
        self.assertNotIn("Reusable", out)
        self.assertNotIn("Check shared MSE", out)

    def metric_fixture(self, frequency=True):
        cfg = gpu.config_for(self.job)
        if not frequency:
            cfg["evaluation"].pop("frequency")
        path = self.root / "raw"
        path.mkdir()
        x = torch.arange(128, dtype=torch.float32).unsqueeze(1) / 128
        rows = []
        for step, factor in [(0, 1), (5, 2)]:
            values = evaluate(x * factor, torch.zeros_like(x), task_type="signal",
                              sample_rate_hz=128, frequency=cfg["evaluation"].get("frequency"))
            rows.append(dict(step=step, **values))
        summary = dict(status="completed", run_id=path.name, completed_steps=5,
                       best=rows[0], final=rows[1])
        for file, value in [("summary.json", summary), ("config.yaml", cfg), ("environment.json", {})]:
            (path / file).write_text(json.dumps(value), encoding="utf-8")
        write_csv(path / "metrics.csv", rows[0].keys(), rows)
        return path, rows

    def test_all_frequency_fields_in_best_and_final_csv(self):
        path, rows = self.metric_fixture()
        fields = set(rows[0]) - {"step", "mse", "train_mse", "psnr", "psnr_reason", "exact_match"}
        self.assertEqual(len(fields), 18)
        output = self.root / "summary.csv"
        with patch("sys.argv", ["collect_results", "--root", str(path), "--output", str(output)]):
            reports.main()
        with output.open(encoding="utf-8-sig", newline="") as f:
            row, = csv.DictReader(f)
        self.assertNotEqual(rows[0]["frequency_mse"], rows[1]["frequency_mse"])
        for label, source in zip(("best", "final"), rows):
            for field in fields:
                value = source[field]
                self.assertEqual(row[f"{label}_{field}"], "" if value is None else str(value))

    def test_legacy_without_frequency_stays_blank(self):
        path, _ = self.metric_fixture(frequency=False)
        row, = collect([path])
        self.assertEqual(row["best_step"], 0)
        self.assertIsNone(row["best_parseval_error"])
        self.assertIsNone(row["final_high_bin_count"])
        self.assertEqual(row["final_psnr_reason"], "no_reference_peak")

    def test_new_frequency_fields_cross_checked(self):
        path, rows = self.metric_fixture()
        rows[0]["low_bin_count"] += 1
        write_csv(path / "metrics.csv", rows[0].keys(), rows)
        with self.assertRaisesRegex(ValueError, "best low_bin_count"):
            list(collect([path]))

    def test_undefined_band_must_not_be_replaced_by_zero(self):
        path, rows = self.metric_fixture()
        self.assertIsNone(rows[1]["high_relative_energy_error"])
        rows[1]["high_relative_energy_error"] = 0
        write_csv(path / "metrics.csv", rows[0].keys(), rows)
        with self.assertRaisesRegex(ValueError, "final high_relative_energy_error"):
            list(collect([path]))

    def test_cpu_mapping_null_metrics_and_repeat(self):
        self.batch([self.job])
        attempt, = gpu.history(self.out)
        path = data.ROOT / attempt["result_path"]
        self.assertEqual(path.name, attempt["run_id"])
        self.assertEqual(json.loads((path / "summary.json").read_text())["run_id"], attempt["run_id"])
        self.assertTrue((path / "best_model.pth").is_file())
        with redirect_stdout(io.StringIO()):
            archive = pack(path, self.root)
        with self.assertRaises(FileExistsError):
            pack(path, self.root)
        with zipfile.ZipFile(archive) as stream:
            self.assertIn("job.json", stream.namelist())
            self.assertNotIn("worker.log", stream.namelist())
            stream.extractall(self.root / "download")
        downloaded, = collect([self.root / "download"])
        self.assertEqual(downloaded["run_id"], attempt["run_id"])
        self.assertIn("SKIP", self.batch([self.job], "--retry-failed"))
        row, = collect([self.out])
        self.assertEqual(row["job_id"], "test1")
        self.assertEqual(row["completed_steps"], 5)
        self.assertIsNone(row["best_psnr"])
        self.assertIsNotNone(row["final_low_freq_error"])
        raw, = collect([path])
        self.assertEqual(raw["run_id"], row["run_id"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            list(collect([self.out, self.out]))
        other = dict(self.job, job_id="repeat")
        self.assertIn("Reusable", self.batch([other]))
        self.assertEqual(len({r["run_id"] for r in collect([self.out])}), 2)

    def test_failure_and_explicit_retry(self):
        bad = dict(self.job, initial_state_sha256="0" * 64)
        self.assertIn("SHA256 mismatch", self.batch([bad], expected=1))
        failed, = collect([self.out])
        self.assertEqual(failed["status"], "failed")
        self.assertNotIn("final_mse", failed)
        self.assertIn("SKIP", self.batch([self.job]))
        self.batch([self.job], "--retry-failed")
        self.assertCountEqual([r["status"] for r in collect([self.out])], ["failed", "completed"])

    def test_preflight_failure_is_recorded(self):
        self.batch([dict(self.job, config_path="configs/missing.yaml")], expected=1)
        row, = gpu.history(self.out)
        self.assertEqual(row["status"], "failed")
        self.assertIn("missing.yaml", row["error_message"])
        self.assertFalse(row["run_id"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_batch(self):
        job = dict(self.job, config_path="configs/smoke_cafe.yaml", data_id="synthetic_rgb")
        self.batch([job], device="cuda")
        row, = collect([self.out])
        self.assertTrue(row["device"].startswith("cuda"))
        self.assertIsNone(row["final_high_freq_error"])
        self.assertTrue((data.ROOT / row["result_path"] / "reconstruction.png").is_file())
