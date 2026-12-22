"""Seed-level aggregation for independent 1D spectral analysis."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from signal_data import SIGNAL_SPECS


MODELS = (
    "mlp",
    "rff",
    "rff_chebyshev",
    "cafe",
    "cafe_plus",
)

CHECKPOINTS = ("best", "last")

RUN_METRICS = (
    "mse",
    "nmse",
    "target_frequency_mse_contribution",
    "off_target_mse_contribution",
    "target_error_share",
    "off_target_error_share",
    "off_target_prediction_mean_square",
    "parseval_error",
    "decomposition_error",
)

FREQUENCY_METRICS = (
    "predicted_amplitude",
    "amplitude_relative_error",
    "phase_error_rad",
    "complex_relative_error",
)


def read_csv(path):

    with Path(path).open(
        encoding="utf-8-sig",
        newline="",
    ) as f:

        return list(csv.DictReader(f))


def write_csv(path, rows):

    if not rows:
        raise ValueError("No output rows")

    with Path(path).open(
        "x",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize_values(seed_values, expected_seeds):
    """Aggregate one nonnegative metric by seed.

    Missing run and undefined metric are tracked separately.
    """

    expected = tuple(sorted(expected_seeds))

    if not expected or len(set(expected)) != len(expected):
        raise ValueError("Invalid expected seed list")

    unexpected = set(seed_values) - set(expected)

    if unexpected:
        raise ValueError(f"Unexpected seeds: {unexpected}")

    missing = []
    undefined = []
    valid = []

    for seed in expected:

        if seed not in seed_values:
            missing.append(seed)
            continue

        raw = seed_values[seed]

        if raw is None or raw == "":
            undefined.append(seed)
            continue

        value = float(raw)

        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid numeric metric")

        valid.append(value)

    n = len(valid)

    if missing:
        status = "INCOMPLETE"

    elif undefined:
        status = "UNDEFINED_VALUES"

    else:
        status = "COMPLETE"

    return {
        "mean": mean(valid) if n else None,
        "sample_sd": stdev(valid) if n >= 2 else None,
        "n_valid": n,
        "n_expected": len(expected),
        "missing_seeds": ";".join(map(str, missing)),
        "undefined_seeds": ";".join(map(str, undefined)),
        "status": status,
    }


def index_records(rows, group_fields, expected_seeds):

    groups = defaultdict(dict)

    for row in rows:

        key = tuple(row[field] for field in group_fields)

        seed = int(row["seed"])

        if seed not in expected_seeds:
            raise ValueError(f"Unexpected seed: {seed}")

        if seed in groups[key]:
            raise ValueError(
                f"Duplicate seed in group: {key}, {seed}"
            )

        groups[key][seed] = row

    return groups


def summarize_group(records, metrics, expected_seeds):

    result = []

    for metric in metrics:

        values = {
            seed: row[metric]
            for seed, row in records.items()
        }

        result.append({
            "metric": metric,
            **summarize_values(values, expected_seeds),
        })

    return result


def validate_inputs(run_rows, freq_rows, audit, pair_checks, kind):

    if not run_rows:
        raise ValueError("No successful run metrics")

    approved = set()
    audit_keys = set()

    for row in audit:

        key = (row["run_id"], row["checkpoint"])

        if key in audit_keys:
            raise ValueError("Duplicate replay audit record")

        audit_keys.add(key)

        if row["status"] not in ("PASS", "FAIL"):
            raise ValueError("Invalid replay audit status")

        if row["status"] == "PASS":
            approved.add(key)

    pair_index = {}

    for row in pair_checks:

        run_id = row["run_id"]

        if run_id in pair_index:
            raise ValueError("Duplicate checkpoint pair record")

        if row["status"] not in ("PASS", "FAIL"):
            raise ValueError("Invalid checkpoint pair status")

        pair_index[run_id] = row

    if set(pair_index) != {key[0] for key in audit_keys}:
        raise ValueError("Audit and checkpoint pair identities differ")

    for run_id, checkpoint in approved:

        pair = pair_index[run_id]

        if pair["status"] != "PASS":
            raise ValueError("Checkpoint pair validation failed")

        if pair["target_equal"].lower() != "true":
            raise ValueError("Checkpoint targets differ")

        if pair["same_step"].lower() == "true":

            if pair["prediction_equal"].lower() != "true":
                raise ValueError("Same-step predictions differ")

        if (
            (run_id, "best") not in approved
            or (run_id, "last") not in approved
        ):
            raise ValueError("Incomplete approved checkpoint pair")

    identities = {}

    for row in run_rows:

        key = (row["run_id"], row["checkpoint"])

        if key in identities:
            raise ValueError("Duplicate replay record")

        if key not in approved:
            raise ValueError("Run has no PASS audit")

        if row["replay_passed"].lower() != "true":
            raise ValueError("Unapproved replay record")

        if row["kind"] != kind:
            raise ValueError("Pilot/formal result mixing is invalid")

        if row["model"] not in MODELS:
            raise ValueError("Unexpected model")

        if row["data_id"] not in SIGNAL_SPECS:
            raise ValueError("Unexpected signal ID")

        if row["checkpoint"] not in CHECKPOINTS:
            raise ValueError("Unexpected checkpoint kind")

        identities[key] = row

    if set(identities) != approved:
        raise ValueError("PASS audit and run metrics differ")

    seen = set()

    for row in freq_rows:

        key = (row["run_id"], row["checkpoint"])

        if key not in identities:
            raise ValueError("Frequency row lacks a valid run")

        parent = identities[key]

        for field in ("model", "data_id", "seed", "step"):

            if row[field] != parent[field]:
                raise ValueError("Frequency/run identity mismatch")

        f = float(row["frequency_hz"])

        expected_freqs = {
            float(component[0])
            for component in SIGNAL_SPECS[row["data_id"]]
        }

        if f not in expected_freqs:
            raise ValueError("Unexpected target frequency")

        identity = (*key, f)

        if identity in seen:
            raise ValueError("Duplicate target-frequency record")

        seen.add(identity)

        if row["phase_valid"].lower() != "true":

            if row["phase_error_rad"] != "":
                raise ValueError("Invalid phase must remain undefined")

    expected_records = {
        (
            row["run_id"],
            row["checkpoint"],
            float(component[0]),
        )
        for row in run_rows
        for component in SIGNAL_SPECS[row["data_id"]]
    }

    if seen != expected_records:
        raise ValueError("Missing target-frequency records")


def aggregate(input_dir, output_dir, *, kind, seeds):

    seeds = tuple(sorted(seeds))

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected unique seeds")

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if output_dir.exists():
        raise FileExistsError(output_dir)

    run_rows = read_csv(
        input_dir / "run_level_metrics.csv"
    )

    freq_rows = read_csv(
        input_dir / "target_frequency_recovery.csv"
    )

    audit = read_csv(
        input_dir / "analysis_audit.csv"
    )

    pair_checks = read_csv(
        input_dir / "checkpoint_pair_checks.csv"
    )

    validate_inputs(
        run_rows,
        freq_rows,
        audit,
        pair_checks,
        kind,
    )

    run_fields = ("model", "data_id", "checkpoint")

    freq_fields = (
        "model",
        "data_id",
        "checkpoint",
        "frequency_hz",
    )

    run_groups = index_records(
        run_rows,
        run_fields,
        seeds,
    )

    # Normalize numeric frequency keys to avoid 3/3.0 mismatch.
    for row in freq_rows:
        row["frequency_hz"] = str(float(row["frequency_hz"]))

    freq_groups = index_records(
        freq_rows,
        freq_fields,
        seeds,
    )

    run_stats = []
    freq_stats = []

    for model in MODELS:

        for data_id, components in SIGNAL_SPECS.items():

            for checkpoint in CHECKPOINTS:

                group_key = (
                    model,
                    data_id,
                    checkpoint,
                )

                base = {
                    "kind": kind,
                    "model": model,
                    "data_id": data_id,
                    "checkpoint": checkpoint,
                }

                for stats in summarize_group(
                    run_groups.get(group_key, {}),
                    RUN_METRICS,
                    seeds,
                ):

                    run_stats.append({
                        **base,
                        **stats,
                    })

                for component in components:

                    f = str(float(component[0]))

                    for stats in summarize_group(
                        freq_groups.get((*group_key, f), {}),
                        FREQUENCY_METRICS,
                        seeds,
                    ):

                        freq_stats.append({
                            **base,
                            "frequency_hz": f,
                            **stats,
                        })

    output_dir.mkdir(parents=True)

    write_csv(
        output_dir / "group_statistics.csv",
        run_stats,
    )

    write_csv(
        output_dir / "frequency_statistics.csv",
        freq_stats,
    )

    print("Experiment kind:", kind)
    print("Expected seeds:", seeds)
    print("Run metric statistics:", len(run_stats))
    print("Frequency metric statistics:", len(freq_stats))

    print(
        "Incomplete run metric groups:",
        sum(
            row["status"] == "INCOMPLETE"
            for row in run_stats
        ),
    )

    print("Output directory:", output_dir)

    print("\nF8.6.1 SEED AGGREGATION: COMPLETED")


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument(
        "--kind",
        choices=("pilot", "formal"),
        required=True,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    aggregate(
        args.input_dir,
        args.output_dir,
        kind=args.kind,
        seeds=args.seeds,
    )


if __name__ == "__main__":
    main()
