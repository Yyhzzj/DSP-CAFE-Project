"""Authorization and reproducibility checks for the single reviewed 1D cohort."""
import json
import re
from pathlib import Path

import torch
import yaml

from scripts.check_data import DEFAULT, ROOT, require

QUEUE = ROOT / "experiments/formal_1d_v1.csv"
APPROVED = "19c865aacef6644124ffef708521fcb85dc7ecf5"


def canonical(cfg):
    return json.dumps(cfg, sort_keys=True, allow_nan=False)


def verify_source(jobs_path, manifest, runner, device):
    from scripts.run_gpu_jobs import git
    require(Path(jobs_path).resolve() == QUEUE and Path(manifest).resolve() == DEFAULT
            and runner == "he" and device == "cuda", "Only the approved he CUDA queue is allowed")
    require(not git("status", "--porcelain"), "Formal tasks require a clean checkout")
    git("diff", "--quiet", APPROVED, "HEAD", "--", "data/manifest.csv",
        "configs/pilot_v1", "experiments/pilot_v1_he.csv", "signal_data.py",
        "models", "losses", "third_party/CAFE")


def validate_row(job, cfg):
    from scripts.run_gpu_jobs import git, read_jobs
    key = job["job_id"]
    require(re.fullmatch(r"f1v1_(low|mix)_(mlp|rff|rfc|caf|cp)_s4[234]", key),
            "Unknown formal job")
    path = f"configs/formal_1d_v1/{key}.yaml"
    registered = read_jobs(QUEUE)
    require(len(registered) == 30 and job in registered and job["runner"] == "he"
            and job["config_path"] == path and job["status"] == "pending"
            and job["initial_state_sha256"], "Not a registered task")
    approved = yaml.safe_load(git("show", f"{APPROVED}:{path}"))
    require(canonical(cfg) == canonical(approved) and cfg["data"]["data_id"] == job["data_id"],
            "Config differs from approved YAML")


def read_attempt(root):
    return json.loads((ROOT / root / "job.json").read_text(encoding="utf8"))


def validate_attempt(cfg, key):
    """Require an active scheduler record, canonical config and verified code pin."""
    from scripts.run_gpu_jobs import read_jobs, verify_version, signature
    if key.startswith("f2v1_"):
        from scripts.image_gate import attempt
        return attempt(cfg, key)
    verify_source(QUEUE, DEFAULT, "he", cfg["device"]["device"])
    job, = [j for j in read_jobs(QUEUE) if j["job_id"] == key]
    root = cfg["output"]["root"]
    require(re.fullmatch(rf"results/gpu_jobs/he/{re.escape(key)}/[0-9a-f]{{12}}", root),
            "Unexpected attempt path")
    state = read_attempt(root)
    original = dict(cfg, output=dict(cfg["output"], root="results"))
    validate_row(job, original)
    head = verify_version(job["git_commit"], Path(job["config_path"]))
    require(state["status"] == "running" and state["actual_commit"] == head
            and state["device"] == "cuda" and state["kind"] == "formal"
            and state["config_key"] == signature(job, original, "cuda")
            and state["expected_initial_sha256"] == job["initial_state_sha256"]
            and all(state[k] == job[k] for k in ("job_id", "runner", "config_path", "git_commit", "data_id")),
            "Formal attempt identity mismatch")
    return job


def check_runtime(trainer, coords, target):
    from scripts.gpu_worker import initial_hash
    from scripts.plan_1d import environment
    from signal_data import make_1d_signal
    job = validate_attempt(trainer.config, trainer.formal_job)
    model = trainer.model
    require(coords.is_cuda and target.is_cuda and not torch.is_autocast_enabled()
            and all(t.dtype == torch.float32 and t.is_cuda
                    for t in (coords, target, *model.parameters(), *model.buffers())),
            "Formal training requires CUDA FP32 without AMP")
    if trainer.task == "image":
        from train import smoke_data
        x, y = smoke_data(trainer.config, coords.device)
    else:
        x, y = make_1d_signal(**trainer.data, device=coords.device)
    require(torch.equal(coords, x) and torch.equal(target, y)
            and initial_hash(model) == job["initial_state_sha256"], "Data or initial state mismatch")
    schedule_ok = trainer.scheduler is None and type(trainer.criterion) is torch.nn.MSELoss
    if trainer.task == "image":
        from losses import build_loss
        expected = build_loss(**trainer.config["loss"], task_type="image", data=trainer.data,
                              evaluation=trainer.config["evaluation"]).to(coords.device)
        scheduler = trainer.scheduler
        schedule_ok = (type(scheduler) is torch.optim.lr_scheduler.CosineAnnealingLR
                       and scheduler.T_max == 6000 and scheduler.eta_min == 1e-5
                       and scheduler.last_epoch == 0 and trainer.options["grad_clip"] == 1
                       and type(trainer.criterion) is type(expected)
                       and getattr(expected, "mix", None) == getattr(trainer.criterion, "mix", None)
                       and all(torch.equal(t, trainer.criterion.state_dict()[k])
                               for k, t in expected.state_dict().items()))
    require(type(trainer.optimizer) is torch.optim.Adam and not trainer.optimizer.state
            and all(g["lr"] == 0.001 and g["weight_decay"] == 0 for g in trainer.optimizer.param_groups)
            and schedule_ok,
            "Unexpected optimizer or loss")
    return dict(environment(), job_id=job["job_id"], initial_state_sha256=job["initial_state_sha256"],
                model_dtype=str(next(model.parameters()).dtype), target_dtype=str(target.dtype),
                seed=trainer.exp["seed"], amp=False, peak_scope="fit including resident tensors",
                batch_time_field="job.json:elapsed_seconds")
