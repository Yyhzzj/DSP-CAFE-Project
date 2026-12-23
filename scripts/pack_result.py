"""Package one successful batch attempt for manual sharing. No network calls."""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_data import ROOT, identifier, require
from scripts.collect_results import describe


def pack(run, output, *, include_energy=False):
    run = run.resolve()
    attempt = run.parent.parent
    metadata = attempt / "job.json"
    job = json.loads(metadata.read_text(encoding="utf-8"))
    identifier(job["job_id"])
    require(run.name == job["run_id"] and run.parent.name in ("smoke", "pilot", "formal")
            and run.parent.name == job.get("kind", "smoke")
            and job["status"] == "completed", "Expected a completed batch run")
    details = describe(run)
    require(details["kind"] == run.parent.name, "Mismatch between directory and config kind")
    require(details.get("status", "completed") == "completed"
            and details["actual_commit"] == job["actual_commit"]
            and details["data_id"] == job["data_id"], "Inconsistent run")
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    names = ["config.yaml", "summary.json", "environment.json", "metrics.csv"]
    if cfg["output"]["save_checkpoint"]:
        names.extend(["best_model.pth", "last_model.pth"])
    if cfg["output"]["save_images"] and details["task_type"] == "image":
        names.extend(["reconstruction.png", "residual.png"])
    energy = None
    if (include_energy or details["kind"] == "formal") and details["task_type"] == "image":
        from scripts.image_energy_log import energy_csv
        energy = energy_csv(run, cfg)
    files = [metadata, *(run / name for name in names)]
    for file in files:
        require(file.is_file() and file.resolve().is_relative_to(attempt), f"Missing/unsafe {file}")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{job['job_id']}__{run.name}.zip"
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        if energy is not None:
            archive.writestr(f"{run.parent.name}/{run.name}/band_energy.csv", energy)
        for file in files:
            archive.write(file, file.relative_to(attempt))
    with path.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest(), path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Exact result_path printed by the runner")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/packages")
    args = parser.parse_args()
    pack(args.run, args.output_dir)
