"""Batch postprocessing for completed one-dimensional signal runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.E_frequency_analysis.replay_1d import (
    replay_checkpoint,
)


def read_manifest(path):

    with Path(path).open(
        encoding="utf-8-sig",
        newline="",
    ) as stream:

        rows = list(csv.DictReader(stream))

    if not rows:
        raise ValueError("Empty run manifest")

    run_ids = [row["run_id"] for row in rows]

    if len(set(run_ids)) != len(run_ids):
        raise ValueError("Duplicate run IDs")

    for row in rows:

        if row["status"] != "completed":
            raise ValueError("Manifest contains incomplete runs")

        if row["task_type"] != "signal":
            raise ValueError("Expected only signal runs")

        if row["kind"] not in ("pilot", "formal"):
            raise ValueError("Unsupported experiment kind")

    return rows


def write_csv(path, records, fieldnames=None):

    if not records and fieldnames is None:
        raise ValueError(f"No records for {path}")

    if fieldnames is None:
        fieldnames = list(records[0])

    with path.open(
        "x",
        encoding="utf-8-sig",
        newline="",
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(records)


def verify_report_identity(row, report):

    expected = {
        "run_id": row["run_id"],
        "model": row["model"],
        "data_id": row["data_id"],
        "seed": int(row["seed"]),
        "experiment_kind": row["kind"],
        "training_git_commit": row["actual_commit"],
    }

    for key, value in expected.items():

        if report[key] != value:
            raise ValueError(
                f"Report identity mismatch: {key}"
            )


def flatten_report(row, report):

    s = report["spectral_analysis"]

    mse = s["mse"]

    target_share = (
        None if mse <= 0
        else s["target_frequency_mse_contribution"] / mse
    )

    off_target_share = (
        None if mse <= 0
        else s["off_target_mse_contribution"] / mse
    )

    return {
        "job_id": row["job_id"],
        "run_id": report["run_id"],
        "kind": report["experiment_kind"],
        "model": report["model"],
        "data_id": report["data_id"],
        "seed": report["seed"],
        "checkpoint": report["checkpoint"],
        "step": report["checkpoint_step"],
        "replay_device": report["replay_device"],
        "mse": mse,
        "nmse": s["nmse"],
        "recorded_mse": (
            report["mse_replay_check"]["recorded"]
        ),
        "replay_mse_float32": report["replay_mse_float32"],
        "mse_absolute_difference": (
            report["mse_replay_check"]["absolute_difference"]
        ),
        "mse_relative_difference": (
            report["mse_replay_check"]["relative_difference"]
        ),
        "frequency_mse": s["frequency_mse"],
        "parseval_error": s["parseval_error"],
        "target_mean_square": s["target_mean_square"],
        "prediction_mean_square": s["prediction_mean_square"],
        "target_frequency_mse_contribution": (
            s["target_frequency_mse_contribution"]
        ),
        "off_target_mse_contribution": (
            s["off_target_mse_contribution"]
        ),
        "target_error_share": target_share,
        "off_target_error_share": off_target_share,
        "off_target_prediction_mean_square": (
            s["off_target_prediction_mean_square"]
        ),
        "off_target_target_mean_square": (
            s["off_target_target_mean_square"]
        ),
        "decomposition_error": s["decomposition_error"],
        "trainable_parameters": (
            report["num_trainable_parameters"]
        ),
        "total_parameters": report["num_total_parameters"],
        "checkpoint_sha256": report["checkpoint_sha256"],
        "config_sha256": report["config_sha256"],
        "replay_passed": report["replay_passed"],
    }


def flatten_recovery(row, report):

    records = []

    for freq in report["spectral_analysis"][
        "target_frequency_recovery"
    ]:

        records.append({
            "job_id": row["job_id"],
            "run_id": report["run_id"],
            "model": report["model"],
            "data_id": report["data_id"],
            "seed": report["seed"],
            "checkpoint": report["checkpoint"],
            "step": report["checkpoint_step"],
            **freq,
        })

    return records


def analyze_batch(
    manifest,
    output_dir,
    *,
    device,
    phase_min_relative_amplitude,
    mse_rtol,
    mse_atol,
    numeric_atol,
):

    rows = read_manifest(manifest)

    output_dir = Path(output_dir)

    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {output_dir}"
        )

    output_dir.mkdir(parents=True)

    report_dir = output_dir / "reports"
    report_dir.mkdir()

    audit = []
    run_metrics = []
    recovery = []
    pair_checks = []

    for row in rows:

        replay_cache = {}

        for kind in ("best", "last"):

            print("REPLAY", row["job_id"], kind, flush=True)

            try:

                report, target, prediction = replay_checkpoint(
                    row["result_path"],
                    checkpoint_kind=kind,
                    device=device,
                    phase_min_relative_amplitude=(
                        phase_min_relative_amplitude
                    ),
                    mse_rtol=mse_rtol,
                    mse_atol=mse_atol,
                )

                verify_report_identity(row, report)

                s = report["spectral_analysis"]

                numeric_pass = (
                    s["parseval_error"] <= numeric_atol
                    and s["decomposition_error"] <= numeric_atol
                )

                passed = bool(
                    report["replay_passed"]
                    and numeric_pass
                )

                report["batch_numeric_check"] = {
                    "numeric_atol": numeric_atol,
                    "passed": numeric_pass,
                }

                report_path = (
                    report_dir
                    / f"{row['run_id']}__{kind}.json"
                )

                with report_path.open(
                    "x",
                    encoding="utf-8",
                ) as stream:

                    json.dump(
                        report,
                        stream,
                        indent=2,
                        allow_nan=False,
                    )

                audit.append({
                    "job_id": row["job_id"],
                    "run_id": row["run_id"],
                    "checkpoint": kind,
                    "status": "PASS" if passed else "FAIL",
                    "error": "" if passed else "Numerical mismatch",
                    "report": report_path.name,
                })

                if passed:

                    run_metrics.append(
                        flatten_report(row, report)
                    )

                    recovery.extend(
                        flatten_recovery(row, report)
                    )

                    replay_cache[kind] = (
                        report,
                        target,
                        prediction,
                    )

                print(
                    "PASS" if passed else "FAIL",
                    row["job_id"],
                    kind,
                    flush=True,
                )

            except Exception as error:

                audit.append({
                    "job_id": row["job_id"],
                    "run_id": row["run_id"],
                    "checkpoint": kind,
                    "status": "FAIL",
                    "error": (
                        f"{type(error).__name__}: {error}"
                    ),
                    "report": "",
                })

                print(
                    "FAIL",
                    row["job_id"],
                    kind,
                    str(error),
                    flush=True,
                )

        if set(replay_cache) != {"best", "last"}:

            pair_checks.append({
                "job_id": row["job_id"],
                "run_id": row["run_id"],
                "same_step": "",
                "target_equal": "",
                "prediction_equal": "",
                "status": "FAIL",
            })

            continue

        best, bt, bp = replay_cache["best"]
        last, lt, lp = replay_cache["last"]

        same_step = (
            best["checkpoint_step"]
            == last["checkpoint_step"]
        )

        target_equal = np.array_equal(bt, lt)

        prediction_equal = (
            np.array_equal(bp, lp) if same_step else None
        )

        pair_pass = bool(
            target_equal
            and (
                not same_step
                or prediction_equal
            )
        )

        pair_checks.append({
            "job_id": row["job_id"],
            "run_id": row["run_id"],
            "same_step": same_step,
            "target_equal": target_equal,
            "prediction_equal": prediction_equal,
            "status": "PASS" if pair_pass else "FAIL",
        })

    write_csv(
        output_dir / "analysis_audit.csv",
        audit,
    )

    write_csv(
        output_dir / "checkpoint_pair_checks.csv",
        pair_checks,
    )

    if run_metrics:

        write_csv(
            output_dir / "run_level_metrics.csv",
            run_metrics,
        )

    if recovery:

        write_csv(
            output_dir / "target_frequency_recovery.csv",
            recovery,
        )

    expected = len(rows) * 2

    failures = sum(
        item["status"] != "PASS"
        for item in audit
    )

    pair_failures = sum(
        item["status"] != "PASS"
        for item in pair_checks
    )

    print("\n===== BATCH ANALYSIS SUMMARY =====")
    print("Runs:", len(rows))
    print("Checkpoint replay attempts:", len(audit))
    print("Successful checkpoint analyses:", len(run_metrics))
    print("Target recovery records:", len(recovery))
    print("Checkpoint replay failures:", failures)
    print("Checkpoint pair failures:", pair_failures)
    print("Output:", output_dir)

    if (
        failures
        or pair_failures
        or len(run_metrics) != expected
    ):
        raise SystemExit(
            "F8.5 BATCH SPECTRAL ANALYSIS: FAILED"
        )

    print("\nF8.5 BATCH SPECTRAL ANALYSIS: PASSED")


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--summary", required=True)

    parser.add_argument("--output-dir", required=True)

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
    )

    parser.add_argument(
        "--phase-min-relative-amplitude",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--mse-rtol",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--mse-atol",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--numeric-atol",
        type=float,
        required=True,
    )

    args = parser.parse_args()

    if not np.isfinite(args.numeric_atol) or args.numeric_atol < 0:
        raise ValueError("Invalid numeric tolerance")

    analyze_batch(
        args.summary,
        args.output_dir,
        device=args.device,
        phase_min_relative_amplitude=(
            args.phase_min_relative_amplitude
        ),
        mse_rtol=args.mse_rtol,
        mse_atol=args.mse_atol,
        numeric_atol=args.numeric_atol,
    )


if __name__ == "__main__":
    main()
