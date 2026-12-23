"""Validate and archive one runner's completed image cohort without overwriting."""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

from scripts.check_data import ROOT, require
from scripts.collect_results import FIELDS, collect
from scripts.image_gate import QUEUES, DATA, audit
from scripts.image_energy_log import energy_csv
from scripts.pack_result import pack
from scripts.run_gpu_jobs import RESULTS, check_history, history, read_jobs, config_for, signature


def archive(runner, output):
    queue = QUEUES[runner]
    audit(queue, DATA, runner, "cuda", True)
    jobs = read_jobs(queue)
    records = history(RESULTS)
    check_history(jobs, records)
    roots = []
    dest = ROOT / "results/packages"
    require(not output.exists(), "Choose fresh summary path")
    for job in jobs:
        key = job["job_id"]
        matches = [r for r in records if r["job_id"] == key and r["status"] == "completed"]
        require(len(matches) == 1, f"{key}: expected one successful run")
        state = matches[0]
        path = ROOT / state["result_path"]
        root = path.parent.parent
        cfg = config_for(job)
        require(root.parent == RESULTS / runner / key and path.name == state["run_id"]
                and state == json.loads((root / "job.json").read_text(encoding="utf8"))
                and state["config_key"] == signature(job, cfg, "cuda")
                and state["initial_state_sha256"] == job["initial_state_sha256"], key)
        roots.append(root)
        name = dest / f"{key}__{path.name}.zip"
        if not name.exists():
            pack(path, dest)
        prefix = f"formal/{path.name}/"
        files = ("config.yaml metrics.csv summary.json environment.json best_model.pth "
                 "last_model.pth reconstruction.png residual.png").split()
        expected = {"job.json"} | {prefix + n for n in files}
        with zipfile.ZipFile(name) as z:
            extra = prefix + "band_energy.csv"
            require(len(z.namelist()) == 10 and set(z.namelist()) == expected | {extra}
                    and z.read(extra) == energy_csv(path, cfg)
                    and all(z.read(n) == (root / n).read_bytes() for n in expected), key)
        print("VERIFIED", name.name, name.stat().st_size, hashlib.sha256(name.read_bytes()).hexdigest())
    rows = list(collect(roots))
    require(len(rows) == 63 and all(r["kind"] == "formal" and r["task_type"] == "image"
            and r["completed_steps"] == 6000 and r["device"].startswith("cuda")
            for r in rows), "Invalid cohort")
    with output.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", choices=QUEUES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive(args.runner, args.output)
