"""Collect only the 30 successful attempts, optionally packing missing ZIPs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

from scripts.check_data import ROOT, require
from scripts.collect_results import FIELDS, collect
from scripts.formal_gate import QUEUE
from scripts.pack_result import pack
from scripts.run_gpu_jobs import RESULTS, check_history, history, read_jobs, config_for, signature


def approved_rows():
    jobs = read_jobs(QUEUE)
    records = history(RESULTS)
    check_history(jobs, records)
    require(len(jobs) == 30, "Incomplete queue")
    roots = []
    for job in jobs:
        matches = [r for r in records if r["job_id"] == job["job_id"] and r["status"] == "completed"]
        require(len(matches) == 1, f"{job['job_id']}: need exactly one completed attempt")
        state = matches[0]
        path = ROOT / state["result_path"]
        root = path.parent.parent
        require(root.parent == RESULTS / "he" / job["job_id"] and
                state == json.loads((root / "job.json").read_text(encoding="utf8")) and
                state["config_key"] == signature(job, config_for(job), "cuda"), "Wrong attempt")
        with (path / "metrics.csv").open(encoding="utf-8-sig", newline="") as f:
            require([int(r["step"]) for r in csv.DictReader(f)] == list(range(0, 6001, 100)),
                    "Incomplete formal curve")
        roots.append(root)
    rows = list(collect(roots))
    require(len(rows) == 30 and all(r["kind"] == "formal" and r["task_type"] == "signal"
            and r["completed_steps"] == 6000 and r["device"].startswith("cuda")
            and r["loss"] == "mse" for r in rows), "Unexpected cohort")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a fresh CSV path")
    rows = approved_rows()
    if args.pack:
        dest = ROOT / "results/packages"
        for row in rows:
            path = ROOT / row["result_path"]
            name = dest / f"{row['job_id']}__{row['run_id']}.zip"
            if not name.exists():
                pack(path, dest)
            names = {"job.json"} | {f"formal/{path.name}/{file}" for file in
                     "config.yaml metrics.csv summary.json environment.json best_model.pth last_model.pth".split()}
            with zipfile.ZipFile(name) as z:
                require(set(z.namelist()) == names and len(z.namelist()) == 7 and
                        all(z.read(f) == (path.parent.parent / f).read_bytes() for f in names),
                        f"Archive mismatch: {name}")
            print("VERIFIED", name.name, name.stat().st_size, hashlib.sha256(name.read_bytes()).hexdigest())
    with args.output.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
