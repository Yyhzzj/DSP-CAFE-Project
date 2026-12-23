"""Collect local or downloaded runs into a new CSV. Never load model weights."""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_data import ROOT, require

IDENTITY = ("job_id owner runner pair_group status run_id git_commit actual_commit data_id "
            "data_sha256 initial_state_sha256 config_key pair_key result_path result_url "
            "started_utc elapsed_seconds error_message").split()
DETAIL = ("model loss seed task_type device gpu python torch torchvision numpy pyyaml cuda_build "
          "trainable_parameters total_parameters completed_steps elapsed_time best_step").split()
# Keep the existing CSV prefix intact for readers that rely on column positions.
LEGACY = "mse psnr psnr_reason low_freq_error mid_freq_error high_freq_error".split()
EXTRA = ["frequency_mse", "frequency_time_mse", "parseval_error"] + [
    f"{band}_{stat}" for band in ("low", "mid", "high")
    for stat in ("bin_count", "mse_contribution", "error_share", "relative_energy_error")
]
METRICS = LEGACY + EXTRA
FIELDS = IDENTITY + DETAIL + [
    f"{label}_{metric}" for group in (LEGACY, EXTRA)
    for label in ("best", "final") for metric in group
] + ["kind", "peak_allocated_bytes", "peak_reserved_bytes", "wall_time"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe(path):
    summary = read(path / "summary.json")
    env = read(path / "environment.json")
    cfg = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
    require(summary["run_id"] == path.name, "run_id differs from directory")
    info = {k: env.get(k) for k in "gpu python torch torchvision numpy pyyaml cuda_build".split()}
    info["kind"] = cfg["experiment"]["kind"]
    if info["kind"] == "formal":
        if cfg["experiment"]["task_type"] == "image":
            from scripts.image_gate import validate_row
            job = read(path.parent.parent / "job.json")
            validate_row(job, dict(cfg, output=dict(cfg["output"], root="results")))
        else:
            require(cfg["experiment"]["task_type"] == "signal", "Unknown formal task")
    for name in ("peak_allocated_bytes", "peak_reserved_bytes", "wall_time"):
        info[name] = summary.get(name)
    for key in ("device", "trainable_parameters", "total_parameters", "completed_steps", "elapsed_time"):
        info[key] = summary.get(key)
    info.update(model=cfg["model"]["name"], loss=cfg["loss"]["name"],
                seed=cfg["experiment"]["seed"], task_type=cfg["experiment"]["task_type"],
                data_id=cfg["data"]["data_id"], actual_commit=summary.get("git_commit"))
    if summary["status"] != "completed":
        info.update(status=summary["status"], error_message=summary.get("error"))
        return info
    require(summary["completed_steps"] == cfg["training"]["num_steps"], "Incomplete update count")
    with (path / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(rows and int(rows[-1]["step"]) == summary["completed_steps"], "Incomplete metric log")
    by_step = {int(row["step"]): row for row in rows}
    for label in ("best", "final"):
        record = summary[label]
        logged = by_step[record["step"]]
        if label == "best":
            info["best_step"] = record["step"]
        else:
            require(record["step"] == summary["completed_steps"], "Incorrect final step")
        for field in METRICS:
            value = record.get(field)
            if field in record and field not in ("psnr", "psnr_reason"):
                cell = logged.get(field)
                actual = None if cell in (None, "") else float(cell)
                require(actual == value, f"{label} {field} differs from CSV")
            elif field == "psnr" and value is not None:
                # Exact matches have a null JSON PSNR and an infinite CSV PSNR.
                require(float(logged[field]) == value, f"{label} {field} differs from CSV")
            info[f"{label}_{field}"] = value
    return info


def display_path(path):
    path = path.resolve()
    return (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()


def collect(roots):
    seen = set()
    for root in roots:
        require(root.is_dir(), f"Missing results directory: {root}")
        attempts = set()
        for file in sorted(root.rglob("job.json")):
            job = read(file)
            attempts.add(file.parent)
            row = {k: job.get(k) for k in IDENTITY + ["device", "loss"]}
            row["result_path"] = display_path(file.parent)
            if job.get("run_id"):
                run_id = job["run_id"]
                require(Path(run_id).name == run_id and run_id not in (".", ".."), "Invalid run_id")
                kind = job.get("kind", "smoke")
                require(kind in ("smoke", "pilot", "formal"), "Unexpected run kind")
                path = file.parent / kind / run_id
                row["result_path"] = display_path(path)
                require(run_id not in seen, f"Duplicate run_id: {run_id}")
                seen.add(run_id)
            if job["status"] == "completed":
                require(job.get("run_id"), "Missing run_id")
                details = describe(path)
                require(details.get("status", "completed") == "completed"
                        and details["data_id"] == job["data_id"]
                        and details["actual_commit"] == job["actual_commit"], "Inconsistent job result")
                require(details["kind"] == kind, "Mismatch between directory and config kind")
                row.update(details)
            yield row

        # Non-batch Trainer output has no job_id. Never guess a matching job.
        for file in sorted(root.rglob("summary.json")):
            if attempts.intersection(file.parents):
                continue
            path = file.parent
            require(path.name not in seen, f"Duplicate run_id: {path.name}")
            seen.add(path.name)
            info = describe(path)
            info.setdefault("status", "completed")
            yield dict(info, run_id=path.name, git_commit=info["actual_commit"],
                       result_path=display_path(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", help="Repeat for separate result trees")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "results" / f"gpu_summary_{stamp}.csv"
    try:
        rows = list(collect(args.root or [ROOT / "results/gpu_jobs"]))
        require(rows, "No attempts or Trainer results found")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for row in rows:
                # Excel may interpret cell contents from imported logs as formulas.
                writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                                 else v for k, v in row.items()})
        print(f"{len(rows)} records -> {output}")
    except (OSError, KeyError, TypeError, ValueError, csv.Error, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
