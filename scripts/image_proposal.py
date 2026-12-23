"""Offline draft builder. No approval, queue writes, or execution."""
import argparse
import csv
import hashlib
import io
import subprocess
import zipfile
from pathlib import Path

import yaml

from losses import validate_loss
from models import build_model
from scripts.check_data import require
from scripts.gpu_worker import initial_hash
from scripts.run_gpu_jobs import git
from training_config import seed_everything

SOURCE = "4df8eb7044cea09fdb57f520b793cfd6cbd57c65"
BASE = "33b8d8432c53c5f16da90abbd872573d2520ddfc"
CAFE = "e4bfb3309f81f7400a6dc18f8e38d464867c9fba"
IMAGES = {"img04": "04.png", "img0891": "0891_half.png", "pepper": "pepper.tiff"}
PREFIX = "configs/formal_2d_v1/"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def allocation(image, side, seed):
    i = list(IMAGES).index(image) * 3 + seed - 42
    return "cai" if (i < 5) == (side == 512) else "he"


def generate():
    require(git("-C", "third_party/CAFE", "rev-parse", "HEAD") == CAFE, "CAFE mismatch")
    archive = subprocess.check_output(["git", "archive", "--format=zip", SOURCE, PREFIX])
    source = zipfile.ZipFile(io.BytesIO(archive))
    records = list(csv.DictReader(source.read(PREFIX + "manifest.csv").decode().splitlines()))
    require(len(records) == 126, "Wrong cohort size")
    files, rows, pairs, states = {}, [], {}, {}
    images = {}
    for image, filename in IMAGES.items():
        path = Path("third_party/CAFE/data") / filename
        git("-C", "third_party/CAFE", "diff", "--exit-code", "HEAD", "--", "data/" + filename)
        images[image] = (path.as_posix(), sha(path.read_bytes()))
    with open("experiments/B_model_tests/param_table.csv", encoding="utf-8-sig") as stream:
        specs = {r["model"]: r for r in csv.DictReader(stream)
                 if r["dimension"] == "2D" and r["hidden_features"] != "auto"}
    for row in records:
        model, loss, image = row["model"], row["loss"], row["image"]
        side, seed = int(row["resolution"]), int(row["seed"])
        block = f"{image}_{side}_s{seed}"
        job = f"f2v1_{model}_{block}" + ("" if loss == "mse" else "_" + loss)
        name = PREFIX + job + ".yaml"
        require(job == row["job_id"] and row["config"] == name and name not in files, job)
        require(side in (256, 512) and seed in (42, 43, 44) and model in specs, job)
        require(loss == "mse" or (model == "cafe_plus" and loss in ("fft", "fft_weighted")), job)
        cfg = yaml.safe_load(source.read(name))
        m, d, e = cfg["model"], cfg["data"], cfg["experiment"]
        require(e["kind"] == "formal" and e["task_type"] == "image" and e["seed"] == seed
                and cfg["device"]["device"] == "cuda" and d["normalize"] is True, job)
        require(d["data_id"] == row["data_id"] == "formal_" + image
                and d["data_path"] == images[image][0] and d["grid_shape"] == [side, side], job)
        require((m["name"], m["input_dim"], m["output_dim"]) == (model, 2, 3), job)
        spec = specs[model]
        fields = "hidden_features hidden_layers cheb_order rff_mapping_size rff_scale num_branches"
        require(m["params"] == {k: float(spec[k]) for k in fields.split() if spec[k] != "-"}, job)
        require(cfg["loss"]["name"] == loss, job)
        validate_loss(**cfg["loss"], task_type="image", data=d, evaluation=cfg["evaluation"])
        seed_everything(seed)
        net = build_model(model, m["params"], 2, 3)
        require(sum(p.numel() for p in net.parameters() if p.requires_grad)
                == int(spec["trainable_parameters"]), job)
        init = initial_hash(net)
        require(states.setdefault((model, seed), init) == init, job)
        if model == "cafe_plus":
            controls = {k: v for k, v in cfg.items() if k != "loss"}
            require(pairs.setdefault(block, controls) == controls, job)
        files[name] = b"# PROPOSAL ONLY - BLOCKED\n" + source.read(name)
        rows.append(dict(job_id=job, status="blocked", runner=allocation(image, side, seed),
                         block=block, pair_group=block if model == "cafe_plus" else "",
                         model=model, loss=loss, config_path=name, config_sha256=sha(files[name]),
                         data_id=d["data_id"], data_sha256=images[image][1],
                         initial_state_sha256=init, proposal=SOURCE, baseline=BASE, submodule=CAFE))
    require(len(pairs) == 18 and len(states) == 15, "Incomplete groups")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    files["proposal.csv"] = out.getvalue().encode()
    return files


def audit_attempts(proposal, attempts):
    """Classify archived attempts offline. Never authorize or launch a job."""
    expected = {r["job_id"]: r for r in proposal}
    require(len(expected) == len(proposal), "Duplicate task")
    blocks, runs, done, active, failed = {}, set(), set(), set(), set()
    for item in proposal:
        group = item["block"]
        require(blocks.setdefault(group, item["runner"]) == item["runner"], group)
    for record in attempts:
        job = record["job_id"]
        require(job in expected, job)
        for field in ("runner", "data_id", "initial_state_sha256", "config_sha256",
                      "data_sha256"):
            require(record[field] == expected[job][field], field)
        status = record["status"]
        require(status in ("completed", "running", "failed"), status)
        if status == "failed":
            failed.add(job)
        elif status == "running":
            require(job not in active, job)
            active.add(job)
        else:
            run = record["run_id"]
            require(run and run not in runs and job not in done, job)
            require(record["completed_steps"] == 6000 and
                    record["steps"] == list(range(0, 6001, 200)), job)
            require(record["archive_verified"] is True and record["replay_verified"] is True, job)
            runs.add(run)
            done.add(job)
    require(not done.intersection(active), "Conflicting state")
    return dict(completed=sorted(done), inspect=sorted(active),
                retry_candidates=sorted(failed - done - active),
                missing=sorted(set(expected) - done - active - failed))


def verify(root, files):
    require({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
            == set(files), "Unexpected or missing file")
    for name, data in files.items():
        require((root / name).read_bytes() == data, f"Changed {name}")


def write_new(root, files):
    root.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    verify(root, files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else write_new)(args.folder, generate())
    print("126 candidate jobs verified. Admission remains closed.")
