"""Collect formal v1 training histories without training or modifying inputs."""
import argparse
import csv
import json
import math
from pathlib import Path

from .formal_trajectory_common import require, sha256, validate_params, cohort_identity


def collect(root, params_path, out):
    params = json.loads(params_path.read_text(encoding="utf-8-sig"))
    validate_params(params)
    if out.exists():
        raise FileExistsError(out)
    summary_path = root / params["summary"]
    manifest_path = root / params["manifest"]

    def read_csv(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    require((sha256(summary_path) == params["summary_sha256"]), "Summary hash mismatch")

    require((sha256(manifest_path) == params["manifest_sha256"]), "Manifest hash mismatch")

    summary = read_csv(summary_path)
    manifest = read_csv(manifest_path)
    cohort_identity(summary, params)
    manifest_by_job = {r["job_id"]: r for r in manifest}

    require((len(summary) == 30), 'Validation failed: len(summary) == 30')
    require((len(manifest) == 30), 'Validation failed: len(manifest) == 30')

    expected_jobs = {r["job_id"] for r in manifest}
    actual_jobs = {r["job_id"] for r in summary}

    require((len(expected_jobs) == 30), 'Validation failed: len(expected_jobs) == 30')
    require((expected_jobs == actual_jobs), 'Validation failed: expected_jobs == actual_jobs')

    expected_steps = list(
        range(
            0,
            params["training_steps"] + 1,
            params["log_interval"],
        )
    )

    require((len(expected_steps) == 61), 'Validation failed: len(expected_steps) == 61')

    history = []
    audit = []
    seen_runs = set()

    for run in summary:

        job_id = run["job_id"]
        run_id = run["run_id"]
        registered = manifest_by_job[job_id]
        require(registered["data_id"] == run["data_id"], f"Manifest data mismatch: {job_id}")
        require(registered["initial_state_sha256"] == run["initial_state_sha256"],
                f"Initial state hash mismatch: {job_id}")

        require((run["status"] == "completed"), "Validation failed: run['status'] == 'completed'")
        require((run["kind"] == "formal"), "Validation failed: run['kind'] == 'formal'")
        require((run["actual_commit"] == params["training_git_commit"]), "Validation failed: run['actual_commit'] == params['training_git_commit']")
        require((int(run["completed_steps"]) == 6000), "Validation failed: int(run['completed_steps']) == 6000")
        require((run_id not in seen_runs), 'Validation failed: run_id not in seen_runs')

        seen_runs.add(run_id)

        run_dir = Path(run["result_path"])

        if not run_dir.is_absolute():
            run_dir = root / run_dir

        metrics_path = run_dir / "metrics.csv"

        if not metrics_path.is_file():
            raise FileNotFoundError(metrics_path)

        rows = read_csv(metrics_path)

        steps = [int(r["step"]) for r in rows]

        require((steps == expected_steps), f"Unexpected evaluation checkpoints: {job_id}")

        mse_values = [float(r["mse"]) for r in rows]

        require((all(
            math.isfinite(v) and v >= 0
            for v in mse_values
        )), f"Invalid MSE: {job_id}")

        final_mse = mse_values[-1]
        best_mse = min(mse_values)

        best_index = mse_values.index(best_mse)
        best_step = steps[best_index]

        require((math.isclose(
            final_mse,
            float(run["final_mse"]),
            rel_tol=params["mse_rtol"],
            abs_tol=params["mse_atol"],
        )), f"Final MSE mismatch: {job_id}")

        require((math.isclose(
            best_mse,
            float(run["best_mse"]),
            rel_tol=params["mse_rtol"],
            abs_tol=params["mse_atol"],
        )), f"Best MSE mismatch: {job_id}")

        require((best_step == int(run["best_step"])), f"Best step mismatch: {job_id}")

        identity = {
            "job_id": job_id,
            "run_id": run_id,
            "kind": "formal",
            "model": run["model"],
            "data_id": run["data_id"],
            "seed": run["seed"],
        }

        for row in rows:
            history.append({
                **row,
                **identity,
            })

        audit.append({
            **identity,
            "evaluation_points": len(rows),
            "initial_step": steps[0],
            "final_step": steps[-1],
            "best_step": best_step,
            "best_mse": best_mse,
            "final_mse": final_mse,
            "metrics_sha256": sha256(metrics_path),
            "status": "PASS",
        })

        print(
            f"PASS {job_id} | "
            f"points={len(rows)} | "
            f"best_step={best_step}"
        )

    require((len(history) == 1830), 'Validation failed: len(history) == 1830')
    require((len(audit) == 30), 'Validation failed: len(audit) == 30')

    keys = {
        (r["job_id"], r["step"])
        for r in history
    }

    require((len(keys) == 1830), 'Validation failed: len(keys) == 1830')

    if out.exists():
        raise FileExistsError(
            "Trajectory directory already exists"
        )

    out.mkdir(parents=True)

    def write_csv(path, records):

        fields = list(dict.fromkeys(
            key
            for row in records
            for key in row
        ))

        with path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as stream:

            writer = csv.DictWriter(
                stream,
                fieldnames=fields,
            )

            writer.writeheader()
            writer.writerows(records)

    write_csv(
        out / "formal_1d_history.csv",
        history,
    )

    write_csv(
        out / "formal_1d_history_audit.csv",
        audit,
    )

    print("\n===== FORMAL HISTORY SUMMARY =====")
    print("Expected runs:", 30)
    print("Collected runs:", len(audit))
    print("Evaluation points per run:", 61)
    print("Total evaluation records:", len(history))
    print("Duplicate records:", len(history) - len(keys))
    print("Audit failures:", 0)
    print("Output:", out)

    print("\nF10.5.2 FORMAL HISTORY COLLECTION: PASSED")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True,
                        help="Original training checkout with the frozen inputs")
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New output directory; existing directories are rejected")
    args = parser.parse_args()
    collect(args.project_root.resolve(), args.params.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
