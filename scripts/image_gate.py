"""Frozen two-dimensional cohort. An additional reviewed release is required to run."""
import csv
import json
import re
from functools import lru_cache

import torch
import yaml

from experiments.C_image_fitting.generate_formal_matrix import matrix
from scripts.check_data import ROOT, load_manifest, require, validate_data
from scripts.gpu_worker import initial_hash
from scripts.run_gpu_jobs import FIELDS, git, read_jobs, signature, verify_version
from training_config import seed_everything
from models import build_model
from losses import validate_loss

DATA = ROOT / "data/formal_images.csv"
QUEUES = {r: ROOT / f"experiments/formal_2d_{r}.csv" for r in ("cai", "he")}
LOCK = ROOT / "experiments/image_release.json"
CAFE = "e4bfb3309f81f7400a6dc18f8e38d464867c9fba"


@lru_cache(maxsize=1)
def expected():
    return {row["job_id"]: (row, cfg) for row, cfg in matrix()}


def generate(pin):
    entries = load_manifest(DATA)
    jobs = []
    states = {}
    for i, (row, cfg) in enumerate(matrix()):
        model, loss, seed = row["model"], row["loss"], row["seed"]
        block = f'{row["image"]}_{row["resolution"]}_s{seed}'
        index = ("img04", "img0891", "pepper").index(row["image"]) * 3 + seed - 42
        runner = "cai" if (index < 5) == (row["resolution"] == 512) else "he"
        spec = cfg["model"]
        seed_everything(seed)
        net = build_model(model, spec["params"], 2, 3)
        init = initial_hash(net)
        require(states.setdefault((model, seed), init) == init, "Initialization mismatch")
        validate_loss(**cfg["loss"], task_type="image", data=cfg["data"], evaluation=cfg["evaluation"])
        job = dict.fromkeys(FIELDS, "")
        job.update(job_id=row["job_id"], owner="王添悦" if loss == "mse" else "郭旭娇",
                   runner=runner, config_path=row["config"], data_id=row["data_id"],
                   data_sha256=entries[row["data_id"]]["sha256"], git_commit=pin,
                   pair_group=block if model == "cafe_plus" else "", priority=str(i+1),
                   status="pending", initial_state_sha256=init)
        validate_data(job, cfg, entries)
        jobs.append(job)
    require(len(states) == 15 and len(set(j["job_id"] for j in jobs)) == 126, "Invalid cohort")
    return jobs


def register():
    pin = git("rev-parse", "HEAD")
    require(not git("status", "--porcelain"), "Commit code and configs first")
    jobs = generate(pin)
    require(not any(p.exists() for p in [LOCK, *QUEUES.values()]), "Release exists")
    for runner, path in QUEUES.items():
        with path.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(j for j in jobs if j["runner"] == runner)
    with LOCK.open("x", encoding="utf8") as f:
        json.dump(dict(pin=pin, approved=False), f, indent=2)


def audit(queue, manifest, runner, device, dry):
    require(queue.resolve() == QUEUES[runner] and manifest.resolve() == DATA and device == "cuda",
            "Wrong image queue, manifest or device")
    lock = json.loads(LOCK.read_text())
    require(dry or lock["approved"] is True, "2D execution locked pending approval")
    require(not git("status", "--porcelain"), "Clean checkout required")
    pin = lock["pin"]
    require(re.fullmatch("[a-f0-9]{40}", pin), "Invalid pin")
    verify_version(pin, "data/formal_images.csv")
    git("diff", "--quiet", pin, "--", "configs/formal_2d_v1")
    require(git("-C", "third_party/CAFE", "rev-parse", "HEAD") == CAFE, "Submodule mismatch")
    jobs = generate(pin)
    for who, path in QUEUES.items():
        rows = read_jobs(path)
        require(len(rows) == 63 and rows == [j for j in jobs if j["runner"] == who],
                "Image queue differs from frozen matrix")
    require({p.name for p in (ROOT / "configs/formal_2d_v1").glob("*.yaml")} ==
            {j["job_id"]+".yaml" for j in jobs}, "Unexpected YAML set")
    for j in jobs:
        validate_row(j, yaml.safe_load((ROOT / j["config_path"]).read_text(encoding="utf8")))


def validate_row(job, cfg):
    row, approved = expected()[job["job_id"]]
    require(job["config_path"] == row["config"] and
            json.dumps(cfg, sort_keys=True) == json.dumps(approved, sort_keys=True),
            "Image config differs from frozen matrix")


def attempt(cfg, key):
    folder = cfg["output"]["root"]
    match = re.fullmatch(rf"results/gpu_jobs/(cai|he)/{re.escape(key)}/[0-9a-f]{{12}}", folder)
    require(match, "Unexpected image attempt")
    runner = match[1]
    audit(QUEUES[runner], DATA, runner, cfg["device"]["device"], False)
    job, = [j for j in read_jobs(QUEUES[runner]) if j["job_id"] == key]
    original = dict(cfg, output=dict(cfg["output"], root="results"))
    validate_row(job, original)
    state = json.loads((ROOT / folder / "job.json").read_text(encoding="utf8"))
    require(state["status"] == "running" and state["actual_commit"] == git("rev-parse", "HEAD")
            and state["expected_initial_sha256"] == job["initial_state_sha256"]
            and state["config_key"] == signature(job, original, "cuda")
            and all(state[k] == job[k] for k in ("runner", "job_id", "data_sha256", "git_commit")),
            "Attempt mismatch")
    return job


if __name__ == "__main__":
    register()
