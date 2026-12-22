"""Read-only preflight for the approved 1D cohort. No training calls."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

import torch
import yaml

from models import build_model
from scripts.check_data import ROOT, load_manifest, require, validate_data
from scripts.gpu_worker import initial_hash
from scripts.run_gpu_jobs import read_jobs, verify_version
from signal_data import make_1d_signal
from training_config import load_config, seed_everything

QUEUE = ROOT / "experiments/formal_1d_v1.csv"
PILOT = ROOT / "experiments/pilot_v1_he.csv"
SEEDS = (42, 43, 44)


def environment():
    """Capture effective settings, without changing TF32 or deterministic algorithms."""
    props = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True, timeout=15).splitlines()
    require(len(set(driver)) == 1, "Cannot identify NVIDIA driver")
    return dict(driver=driver[0], gpu=props.name, total_bytes=props.total_memory,
                torch=str(torch.__version__), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
                matmul_precision=torch.get_float32_matmul_precision(),
                autocast=torch.is_autocast_enabled(),
                default_dtype=str(torch.get_default_dtype()),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cublas_workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
                tf32_override=os.getenv("NVIDIA_TF32_OVERRIDE"))


def expected():
    """Restrict the plan to the ten reviewed pilot templates and three seeds."""
    seen = set()
    for pilot in read_jobs(PILOT):
        for seed in SEEDS:
            cfg = load_config(ROOT / pilot["config_path"])
            group = pilot["job_id"].removeprefix("p1_")
            key = f"f1v1_{group}_s{seed}"
            cfg["experiment"].update(kind="formal", seed=seed, experiment_name="f1v1")
            cfg["training"]["num_steps"] = 6000
            require(cfg["training"] == dict(num_steps=6000, optimizer="adam",
                    learning_rate=0.001, scheduler=None, weight_decay=0,
                    grad_clip=None, log_interval=100), "Unexpected training plan")
            require(cfg["experiment"]["task_type"] == "signal" and
                    cfg["loss"] == {"name": "mse", "params": {}} and
                    cfg["device"]["device"] == "cuda", "Invalid scope")
            identity = (cfg["data"]["data_id"], cfg["model"]["name"], seed)
            require(identity not in seen, "Duplicate condition")
            seen.add(identity)
            yield key, cfg, pilot
    require(len(seen) == 30, "Incomplete plan")


def audit(queue=QUEUE, *, show=False):
    jobs = read_jobs(queue)
    plans = list(expected())
    require(len(jobs) == len(plans), "Wrong job count")
    manifest = load_manifest()
    with (ROOT / "experiments/B_model_tests/param_table.csv").open(encoding="utf-8-sig") as f:
        params = {r["model"]: r for r in csv.DictReader(f) if r["dimension"] == "1D"}
    existing = {r["job_id"] for p in (PILOT, ROOT/"experiments/gpu_jobs.csv",
                ROOT/"experiments/pilot_v1_cai.csv") for r in read_jobs(p)}
    matrices = {}
    for i, (job, (key, cfg, pilot)) in enumerate(zip(jobs, plans), 1):
        path = f"configs/formal_1d_v1/{key}.yaml"
        require(key not in existing and job["job_id"] == key and job["config_path"] == path
                and job["runner"] == "he" and job["owner"] == pilot["owner"]
                and job["priority"] == str(i) and job["status"] == "pending"
                and not job["pair_group"] and job["git_commit"] == jobs[0]["git_commit"],
                f"Invalid assignment: {key}")
        verify_version(job["git_commit"], Path(path))
        from scripts.formal_gate import validate_row
        validate_row(job, cfg)
        actual = yaml.safe_load((ROOT / path).read_text(encoding="utf8"))
        require(json.dumps(actual, sort_keys=True) == json.dumps(cfg, sort_keys=True),
                f"Template mismatch: {key}")
        validate_data(job, actual, manifest)
        seed = cfg["experiment"]["seed"]
        seed_everything(seed)
        if i == 1:
            print("PREFLIGHT", json.dumps(environment(), sort_keys=True))
        coords, y = make_1d_signal(**cfg["data"], device="cuda")
        require(coords.shape == y.shape == (1024, 1) and torch.isfinite(y).all(), key)
        spec = cfg["model"]
        name = spec["name"]
        model = build_model(name, spec["params"], 1, 1).to("cuda")
        row = params[name]
        count = sum(p.numel() for p in model.parameters())
        require(count == int(row["trainable_parameters"]) and
                all(p.requires_grad for p in model.parameters()), key)
        for field, value in spec["params"].items():
            require(float(row[field]) == value, field)
        if name != "mlp":
            b = model.encoder_rff.B
            require(b.shape == (88, 1) and not b.requires_grad and
                    torch.equal(matrices.setdefault(seed, b), b), "RFF mismatch")
        digest = initial_hash(model)
        require(digest == job["initial_state_sha256"], key)
        if seed == 42:
            require(digest == pilot["initial_state_sha256"], "Pilot mismatch")
        if show:
            print("PLAN", key, "he cuda", count, "6000 updates 61 evaluations")
    print("Validated 30 configurations and initial states")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", required=True, action="store_true")
    parser.parse_args()
    audit(show=True)
