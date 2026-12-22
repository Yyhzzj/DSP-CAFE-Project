"""Synthetic regression tests; never start training."""
import contextlib
import csv
import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from experiments.E_frequency_analysis.formal_trajectory_common import (
    sha256, validate_params, cohort_identity,
)
from experiments.E_frequency_analysis.collect_1d_history import collect
from experiments.E_frequency_analysis.analyze_1d_trajectories import (
    first_crossing, validate_history,
)


def params_fixture():
    return dict(status="frozen", experiment_kind="formal",
                training_git_commit="be1db551e01d3e2f3be484f5676047366ba68151",
                expected_runs=30, expected_checkpoints=60,
                training_steps=6000, log_interval=100,
                models=["mlp", "rff", "rff_chebyshev", "cafe", "cafe_plus"],
                data_ids=["signal_low_3hz_v1", "signal_mix_3_15_40hz_v1"],
                seeds=[42, 43, 44], phase_min_relative_amplitude=1e-6,
                mse_rtol=1e-6, mse_atol=1e-12, numeric_atol=1e-12,
                relative_energy_tol=1e-12, convergence_relative_error=.01,
                summary="summary.csv", manifest="manifest.csv")


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fixture(root):
    p = params_fixture()
    summary, manifest, history = [], [], []
    for i, (d, m, s) in enumerate(itertools.product(p["data_ids"], p["models"], p["seeds"])):
        job = f"synthetic_{i}"
        run = root / job
        run.mkdir()
        meta = dict(job_id=job, run_id=job, kind="formal", model=m, data_id=d, seed=str(s))
        record = dict(meta, status="completed", actual_commit=p["training_git_commit"],
                      completed_steps="6000", result_path=job, initial_state_sha256="fixture",
                      final_mse=".02", best_mse=".005", best_step="100",
                      trainable_parameters="100", elapsed_time="2",
                      peak_allocated_bytes="1024", peak_reserved_bytes="2048")
        summary.append(record)
        manifest.append(dict(job_id=job, data_id=d, initial_state_sha256="fixture"))
        rows = []
        for step in range(0,6001,100):
            value = ".005" if step == 100 else ".02"
            rows.append(dict(step=str(step), mse=value, low_relative_energy_error=value,
                             mid_relative_energy_error=value if d==p["data_ids"][1] else "",
                             high_relative_energy_error=value if d==p["data_ids"][1] else ""))
        history.extend(dict(row, **meta) for row in rows)
        write(run / "metrics.csv", rows)
    write(root / p["summary"], summary)
    write(root / p["manifest"], manifest)
    for k in ("summary", "manifest"):
        p[k+"_sha256"] = sha256(root/p[k])
    (root/"params.json").write_text(json.dumps(p), encoding="utf-8")
    return p, summary, history


class TrajectoryTests(unittest.TestCase):
    def test_first_observed_and_inclusive_threshold(self):
        self.assertEqual(first_crossing(np.array([1,.01,.5]), [0,100,200], .01), ("REACHED",100))

    def test_undefined_not_zero(self):
        self.assertEqual(first_crossing(np.array([np.nan,np.nan]), [0,100], .01), ("UNDEFINED",""))

    def test_not_reached(self):
        self.assertEqual(first_crossing(np.array([1,.02]), [0,100], .01), ("NOT_REACHED",""))

    def test_zero_is_valid_hit(self):
        self.assertEqual(first_crossing(np.array([0.,1.]), [0,100], .01), ("REACHED",0))

    def test_frozen_threshold_change(self):
        p = params_fixture()
        p["convergence_relative_error"] = .02
        with self.assertRaises(ValueError):
            validate_params(p)

    def test_full_collection_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            p,s,h = fixture(root)
            with contextlib.redirect_stdout(io.StringIO()):
                collect(root,root/"params.json",root/"out")
            self.assertEqual(read(root/"out/formal_1d_history.csv"),h)
            self.assertEqual(len(read(root/"out/formal_1d_history_audit.csv")),30)
            validate_history(h,s,p)
            with self.assertRaises(FileExistsError):
                collect(root,root/"params.json",root/"out")

    def test_bad_manifest_hash(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            fixture(root)
            (root/"manifest.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError,"Manifest hash mismatch"):
                collect(root,root/"params.json",root/"out")

    def test_duplicate_history_step(self):
        with tempfile.TemporaryDirectory() as t:
            p,s,h=fixture(Path(t))
            h[1]["step"]=h[0]["step"]
            with self.assertRaises(ValueError):
                validate_history(h,s,p)

    def test_invalid_metric(self):
        with tempfile.TemporaryDirectory() as t:
            p,s,h=fixture(Path(t))
            h[0]["mse"]="nan"
            with self.assertRaises(ValueError):
                validate_history(h,s,p)

    def test_identity_mismatch(self):
        with tempfile.TemporaryDirectory() as t:
            p,s,h=fixture(Path(t))
            h[0]["run_id"]="wrong"
            with self.assertRaises(ValueError):
                validate_history(h,s,p)

    def test_missing_defined_band(self):
        with tempfile.TemporaryDirectory() as t:
            p,s,h=fixture(Path(t))
            h[0]["low_relative_energy_error"]=""
            with self.assertRaises(ValueError):
                validate_history(h,s,p)


if __name__ == "__main__":
    unittest.main()
