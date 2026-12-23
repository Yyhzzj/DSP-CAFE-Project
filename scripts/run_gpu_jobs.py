"""Execute assigned smoke, pilot or approved 1D jobs, leaving the shared queue and Git untouched."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_data import (DEFAULT, ROOT, identifier, load_manifest, local_file,
                                read_rows, relative, require, validate_data)
from scripts.gpu_worker import write_json
from training_config import load_config, resolve_device

QUEUE = ROOT / "experiments/gpu_jobs.csv"
RESULTS = ROOT / "results/gpu_jobs"
FIELDS = ("job_id owner runner config_path data_id data_sha256 git_commit pair_group priority "
          "status run_id result_path result_url elapsed_seconds error_message initial_state_sha256").split()


def read_jobs(path):
    jobs = list(read_rows(path, FIELDS))
    groups = {}
    for job in jobs:
        key = job["job_id"]
        require(job["owner"] and job["runner"] in ("cai", "he"), f"{key}: owner/runner")
        require(not job["result_url"] or job["result_url"].startswith("https://"),
                f"{key}: result_url must use HTTPS")
        require(job["status"] in ("pending", "running", "completed", "failed", "superseded"),
                f"{key}: status")
        require(re.fullmatch(r"[1-9][0-9]*", job["priority"]), f"{key}: priority")
        require(re.fullmatch("[0-9a-f]{40}", job["git_commit"]), f"{key}: git_commit")
        identifier(job["data_id"])
        for field in ("data_sha256", "initial_state_sha256"):
            require(not job[field] or re.fullmatch("[0-9a-f]{64}", job[field]), f"{key}: {field}")
        cfg_path = relative(job["config_path"])
        require(cfg_path.suffix.lower() in (".yaml", ".yml"), f"{key}: expected YAML")
        if job["result_path"]:
            relative(job["result_path"])
        if job["elapsed_seconds"]:
            require(re.fullmatch(r"[0-9]+(\.[0-9]+)?", job["elapsed_seconds"]), f"{key}: elapsed")
        group = job["pair_group"]
        if group:
            identifier(group)
            require(groups.setdefault(group, job["runner"]) == job["runner"],
                    f"{group}: pair_group requires a single runner")
    return jobs


def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    require(result.returncode == 0, f"Git check failed: {result.stderr.strip() or args[0]}")
    return result.stdout.strip()


def verify_version(pin, config_path):
    # Queue/docs can follow the pinned code commit without a self-referential SHA.
    git("merge-base", "--is-ancestor", pin, "HEAD")
    git("ls-files", "--error-unmatch", "--", config_path)
    paths = ["*.py", "third_party/CAFE", "requirements.txt", "environment.yml", config_path]
    git("diff", "--quiet", pin, "HEAD", "--", *paths)
    git("diff", "--quiet", pin, "--", *paths)
    require(git("-C", "third_party/CAFE", "rev-parse", "HEAD") ==
            git("rev-parse", f"{pin}:third_party/CAFE"), "CAFE submodule mismatch")
    require(not git("ls-files", "--others", "--exclude-standard", "--", "*.py"),
            "Untracked Python files may change the pinned code")
    return git("rev-parse", "HEAD")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def config_for(job, *, validate=False):
    path = local_file(job["config_path"])
    cfg = load_config(path) if validate else yaml.safe_load(path.read_text(encoding="utf-8"))
    require(isinstance(cfg, dict) and isinstance(cfg.get("data"), dict), "Invalid YAML config")
    if cfg["data"].get("data_path") is not None:
        cfg["data"]["data_path"] = relative(cfg["data"]["data_path"]).as_posix()
    return cfg


def signature(job, cfg, device, *, paired=False):
    # Ignore labels and output location. Compare all scientific and logging settings.
    exp = {k: v for k, v in cfg["experiment"].items() if k != "experiment_name"}
    out = {k: v for k, v in cfg["output"].items() if k != "root"}
    spec = {**cfg, "experiment": exp, "output": out, "device": device}
    if paired:
        spec.pop("loss")
    return fingerprint([job["git_commit"], job["data_sha256"], spec])


def completed_hash(record):
    """Validate the measured state, including expectations inherited from a pair."""
    measured = record.get("initial_state_sha256")
    expected = record.get("expected_initial_sha256")
    require(isinstance(measured, str) and re.fullmatch("[0-9a-f]{64}", measured)
            and (not expected or expected == measured),
            f"{record['job_id']}: missing or inconsistent completed initial_state_sha256")
    return measured


def check_history(jobs, records):
    """Check identity before eligibility, including skipped jobs and failed retries."""
    by_id = {job["job_id"].lower(): job for job in jobs}
    keys = ("job_id", "runner", "config_path", "git_commit", "data_id", "data_sha256", "pair_group")
    for old in records:
        job = by_id.get(old["job_id"].lower())
        if job is None:
            continue
        for key in keys:
            require(job[key] == old.get(key), f"{job['job_id']}: {key} changed, use a new ID")
        if old["status"] == "completed":
            measured = completed_hash(old)
            require(not job["initial_state_sha256"] or job["initial_state_sha256"] == measured,
                    f"{job['job_id']}: initial_state_sha256 differs from completed run")


def preflight(job, jobs, entries, device, records):
    actual = verify_version(job["git_commit"], relative(job["config_path"]).as_posix())
    cfg = config_for(job)
    if cfg["experiment"]["kind"] == "formal":
        if job["job_id"].startswith("f2v1_"):
            from scripts.image_gate import validate_row
        else:
            from scripts.formal_gate import validate_row
        require(device == "cuda", "CUDA required")
        validate_row(job, cfg)
    else:
        cfg = config_for(job, validate=True)
    validate_data(job, cfg, entries)
    resolve_device(device)
    group = job["pair_group"]
    pair_key = signature(job, cfg, device, paired=True)
    key = signature(job, cfg, device)
    hashes = {job["initial_state_sha256"]}
    shared = []
    for other in jobs:
        if job == other or other["status"] == "superseded":
            continue
        paired = group and group == other["pair_group"]
        if job["job_id"].startswith("f2v1_") and not paired:
            # Full cohort uniqueness already verified against the frozen matrix.
            continue
        try:
            spec = config_for(other)
            same = signature(other, spec, device) == key
        except (OSError, KeyError, ValueError, TypeError, yaml.YAMLError):
            if paired:
                raise
            continue
        if paired:
            require(signature(other, spec, device, paired=True) == pair_key,
                    f"{group}: paired settings differ beyond loss")
            hashes.add(other["initial_state_sha256"])
        if same:
            print(f"WARN duplicate config: {job['job_id']} / {other['job_id']}")
        if (other["status"] == "completed" and isinstance(spec.get("loss"), dict)
                and spec["loss"].get("name") == "mse"
                and signature(other, spec, device, paired=True) == pair_key):
            shared.append(other)
    candidates = []
    for old in records:
        if old["status"] != "completed":
            continue
        if group and old["pair_group"] == group:
            require(old.get("data_sha256") == job["data_sha256"],
                    f"{group}: prior pair data_sha256 differs")
            require(old["pair_key"] == pair_key and old["runner"] == job["runner"],
                    f"{group}: prior pair settings differ")
            hashes.add(completed_hash(old))
        if old.get("data_sha256") == job["data_sha256"] and (
                old["config_key"] == key or (old["pair_key"] == pair_key and old["loss"] == "mse")):
            candidates.append(old)
    hashes.discard("")
    require(len(hashes) <= 1, "Conflicting initial model hashes")
    expected = next(iter(hashes), "")
    for other in shared:
        if not expected or other["initial_state_sha256"] == expected:
            print("Check shared MSE baseline, including device and initial hash:",
                  other["job_id"], other["result_url"] or other["run_id"])
    for old in candidates:
        measured = completed_hash(old)
        if not expected or measured == expected:
            kind = "result" if old["config_key"] == key else "MSE"
            print(f"Reusable {kind} candidate: {old['job_id']} {old['run_id']}")
    meta = dict(actual_commit=actual, config_key=key, pair_key=pair_key, loss=cfg["loss"]["name"])
    return cfg, meta, expected


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def history(root):
    return [read_json(path) for path in sorted(root.glob("*/*/*/job.json"))]


def eligible(job, records, retry):
    previous = [r for r in records if r["job_id"] == job["job_id"]]
    if any(r["status"] in ("completed", "running") for r in previous):
        return False
    if job["status"] in ("completed", "running", "superseded"):
        return False
    return retry if previous or job["status"] == "failed" else True


def launch(path, state, cfg, expected):
    cfg["device"]["device"] = state["device"]
    cfg["output"]["root"] = path.relative_to(ROOT).as_posix()
    write_json(path / "request.json", {"config": cfg, "expected": expected, "job_id": state["job_id"]})
    log = path / "worker.log"
    with log.open("wb") as stream:
        result = subprocess.run([sys.executable, "-B", "-m", "scripts.gpu_worker", str(path)],
                                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    receipt = path / "receipt.json"
    if receipt.exists():
        info = read_json(receipt)
        state["initial_state_sha256"] = info["initial_state_sha256"]
        if info.get("run_id"):
            run = path / cfg["experiment"]["kind"] / info["run_id"]
            state.update(run_id=run.name, result_path=run.relative_to(ROOT).as_posix())
    if result.returncode:
        tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        raise RuntimeError(tail[-1] if tail else f"Worker exit {result.returncode}")
    require(state["run_id"], "Missing run receipt")
    summary = read_json(run / "summary.json")
    require(summary["status"] == "completed" and summary["run_id"] == run.name
            and summary["git_commit"] == state["actual_commit"]
            and summary["data_id"] == state["data_id"]
            and summary["completed_steps"] == cfg["training"]["num_steps"],
            "Trainer did not confirm the requested run")
    files = ["config.yaml", "environment.json", "metrics.csv"]
    if cfg["output"]["save_checkpoint"]:
        files += ["best_model.pth", "last_model.pth"]
    if cfg["output"]["save_images"] and cfg["experiment"]["task_type"] == "image":
        files += ["reconstruction.png", "residual.png"]
    for name in files:
        require((run / name).stat().st_size > 0, f"Missing output: {name}")


def execute(job, jobs, records, args):
    state = dict(job, status="running", device=args.device, error_message="", elapsed_seconds=None,
                 run_id="", result_path="", result_url="", initial_state_sha256="",
                 expected_initial_sha256=job["initial_state_sha256"],
                 started_utc=datetime.now(timezone.utc).isoformat())
    path = RESULTS / job["runner"] / job["job_id"] / uuid4().hex[:12]
    started = time.monotonic()
    if not args.dry_run:
        path.mkdir(parents=True, exist_ok=False)
        write_json(path / "job.json", state)
    try:
        entries = load_manifest(args.manifest)
        cfg, meta, expected = preflight(job, jobs, entries, args.device, records)
        state.update(meta, expected_initial_sha256=expected, kind=cfg["experiment"]["kind"])
        if args.dry_run:
            print("PLAN", job["priority"], job["job_id"], job["config_path"], args.device,
                  f"runner={args.runner} config_key={state['config_key']}" if state["kind"] == "formal" else "")
            return True
        write_json(path / "job.json", state)
        print("RUN", job["job_id"], flush=True)
        launch(path, state, cfg, expected)
        state["status"] = "completed"
        print("OK", state["job_id"], state["result_path"])
        return True
    except (Exception, KeyboardInterrupt) as exc:
        state.update(status="failed", error_message=f"{type(exc).__name__}: {exc}")
        print("FAILED", job["job_id"], state["error_message"], file=sys.stderr)
        if isinstance(exc, KeyboardInterrupt):
            raise
        return False
    finally:
        if not args.dry_run:
            state["elapsed_seconds"] = round(time.monotonic() - started, 6)
            write_json(path / "job.json", state)
            records.append(state)


def batch(args, jobs):
    records = history(RESULTS)
    check_history(jobs, records)
    failures = 0
    for job in sorted(jobs, key=lambda j: int(j["priority"])):
        if job["runner"] != args.runner or (args.job_id and args.job_id != job["job_id"]):
            continue
        if not eligible(job, records, args.retry_failed):
            print("SKIP", job["job_id"], "superseded" if job["status"] == "superseded"
                  else "check status or --retry-failed")
            continue
        if not execute(job, jobs, records, args):
            failures += 1
    return int(bool(failures))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, choices=("cai", "he"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--jobs", type=Path, default=QUEUE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    parser.add_argument("--job-id")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        jobs = read_jobs(args.jobs)
        from scripts.formal_gate import QUEUE as formal_queue, verify_source
        from scripts.image_gate import QUEUES, audit as image_audit
        if args.jobs.resolve() in QUEUES.values():
            from scripts.plan_1d import environment
            image_audit(args.jobs, args.manifest, args.runner, args.device, args.dry_run)
            print("PREFLIGHT", json.dumps(environment(), sort_keys=True))
        elif args.jobs.resolve() == formal_queue:
            from scripts.plan_1d import audit
            verify_source(args.jobs, args.manifest, args.runner, args.device)
            audit()
            print("Verified approved queue: runner=he device=cuda")
        else:
            require(not any(j["job_id"].startswith(("f1v1_", "f2v1_")) for j in jobs),
                    "Reserved formal IDs require the approved queue")
        if args.job_id:
            require(any(j["job_id"] == args.job_id and j["runner"] == args.runner for j in jobs),
                    "Unknown job_id or different runner")
        if args.dry_run:
            return batch(args, jobs)
        RESULTS.mkdir(parents=True, exist_ok=True)
        lock = RESULTS / (args.runner + ".lock")
        with lock.open("x") as stream:
            stream.write(str(os.getpid()))
        try:
            return batch(args, jobs)
        finally:
            lock.unlink()
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
