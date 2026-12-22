"""Analyze formal v1 trajectories and generate the three archived figures."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .formal_trajectory_common import require, sha256, validate_params, cohort_identity


def first_crossing(y, steps, threshold):
    hits = np.flatnonzero(np.isfinite(y) & (y <= threshold))
    if np.isnan(y).all():
        return "UNDEFINED", ""
    if len(hits) == 0:
        return "NOT_REACHED", ""
    return "REACHED", int(steps[hits[0]])


def validate_history(history, summary, params):
    expected_steps = list(range(0, params["training_steps"] + 1, params["log_interval"]))
    by_job = {r["job_id"]: r for r in summary}
    groups = {job: [] for job in by_job}
    for row in history:
        job = row["job_id"]
        require(job in by_job, "Unknown history job")
        spec = by_job[job]
        for key in ("run_id", "kind", "model", "data_id", "seed"):
            require(row[key] == spec[key], f"History identity mismatch: {job}/{key}")
        groups[job].append(row)
        mse = float(row["mse"])
        require(math.isfinite(mse) and mse >= 0, "Invalid history MSE")
        for band in ("low", "mid", "high"):
            val = row[f"{band}_relative_energy_error"]
            if val != "":
                number = float(val)
                require(math.isfinite(number) and number >= 0, "Invalid band error")
    for job, rows in groups.items():
        rows = sorted(rows, key=lambda r: int(r["step"]))
        require([int(r["step"]) for r in rows] == expected_steps,
                f"Bad or duplicate steps: {job}")
        values = [float(r["mse"]) for r in rows]
        best = min(values)
        spec = by_job[job]
        require(expected_steps[values.index(best)] == int(spec["best_step"]),
                f"Best step mismatch: {job}")
        for actual, key in ((best, "best_mse"), (values[-1], "final_mse")):
            require(math.isclose(actual, float(spec[key]), rel_tol=params["mse_rtol"],
                                 abs_tol=params["mse_atol"]), f"{key} mismatch: {job}")
        for band in ("low", "mid", "high"):
            present = [r[f"{band}_relative_energy_error"] != "" for r in rows]
            expected_defined = spec["data_id"] == params["data_ids"][1] or band == "low"
            require(all(present) if expected_defined else not any(present),
                    f"Unexpected band validity: {job}/{band}")
    for model in params["models"]:
        rows = [r for r in summary if r["model"] == model]
        require(len({r["trainable_parameters"] for r in rows}) == 1,
                f"Inconsistent parameter count: {model}")
        for r in rows:
            for key in ("elapsed_time", "peak_allocated_bytes", "peak_reserved_bytes"):
                value = float(r[key])
                require(math.isfinite(value) and value >= 0, f"Invalid resource value: {key}")


def analyze(root, params_path, history_path, out):
    params = json.loads(params_path.read_text(encoding="utf-8-sig"))
    validate_params(params)
    if out.exists():
        raise FileExistsError(out)
    def read_csv(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def write_csv(path, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    history = read_csv(
        history_path
    )

    summary_path = root / params["summary"]
    require(sha256(summary_path) == params["summary_sha256"], "Summary hash mismatch")
    summary = read_csv(summary_path)
    cohort_identity(summary, params)
    validate_history(history, summary, params)

    require((len(history) == 1830), 'Validation failed: len(history) == 1830')
    require((len(summary) == 30), 'Validation failed: len(summary) == 30')

    if out.exists():
        raise FileExistsError(out)

    out.mkdir(parents=True)

    models = [
        "mlp", "rff", "rff_chebyshev",
        "cafe", "cafe_plus"
    ]

    labels = {
        "mlp": "MLP",
        "rff": "RFF",
        "rff_chebyshev": "RFF-Chebyshev",
        "cafe": "CAFE",
        "cafe_plus": "CAFE+",
    }

    colors = dict(zip(models, [
        "#2563eb", "#f59e0b", "#16a34a",
        "#dc2626", "#9333ea"
    ]))

    data_ids = params["data_ids"]
    titles = [
        "Low-frequency signal",
        "Mixed-frequency signal"
    ]

    seeds = params["seeds"]

    steps = np.arange(
        0,
        params["training_steps"] + 1,
        params["log_interval"],
    )

    threshold = params["convergence_relative_error"]

    def series(data_id, model, seed, metric):

        rows = sorted(
            [
                r for r in history
                if r["data_id"] == data_id
                and r["model"] == model
                and int(r["seed"]) == seed
            ],
            key=lambda r: int(r["step"]),
        )

        require((len(rows) == len(steps)), 'Validation failed: len(rows) == len(steps)')
        require(([int(r["step"]) for r in rows] == steps.tolist()), "Validation failed: [int(r['step']) for r in rows] == steps.tolist()")

        return np.array([
            float(r[metric]) if r[metric] else np.nan
            for r in rows
        ])

    def positive(values):
        values = np.asarray(values, dtype=float)
        return np.where(values > 0, values, np.nan)

    # 1. Overall MSE convergence.

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5),
        sharey=True
    )

    for ax, data_id, title in zip(
        axes, data_ids, titles
    ):
        for model in models:

            ys = np.array([
                series(data_id, model, seed, "mse")
                for seed in seeds
            ])

            for y in ys:
                ax.plot(
                    steps, positive(y),
                    color=colors[model],
                    alpha=0.18,
                    linewidth=0.85,
                )

            ax.plot(
                steps, positive(ys.mean(axis=0)),
                color=colors[model],
                label=labels[model],
                linewidth=1.8,
            )

        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Optimizer updates")
        ax.set_ylabel("MSE")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)

    fig.suptitle(
        "Formal 1D convergence: seed mean and individual traces"
    )

    fig.tight_layout()
    fig.savefig(
        out / "04_formal_overall_convergence.png",
        dpi=200
    )
    plt.close(fig)

    # 2. Mixed-signal relative band convergence.

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.8),
        sharey=True
    )

    for ax, band in zip(
        axes, ["low", "mid", "high"]
    ):
        metric = f"{band}_relative_energy_error"

        for model in models:

            ys = np.array([
                series(data_ids[1], model, seed, metric)
                for seed in seeds
            ])

            for y in ys:
                ax.plot(
                    steps, positive(y),
                    color=colors[model],
                    alpha=0.15,
                    linewidth=0.8
                )

            ax.plot(
                steps, positive(ys.mean(axis=0)),
                color=colors[model],
                linewidth=1.7,
                label=labels[model],
            )

        ax.axhline(
            threshold,
            color="black",
            linestyle="--",
            linewidth=1,
            label="Frozen threshold"
        )

        ax.set_title(f"{band.capitalize()} band")
        ax.set_yscale("log")
        ax.set_xlabel("Optimizer updates")
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Relative residual energy")
    axes[-1].legend(fontsize=8)

    fig.suptitle("Mixed-frequency signal: band convergence")
    fig.tight_layout()
    fig.savefig(
        out / "05_formal_band_convergence.png",
        dpi=200
    )
    plt.close(fig)

    # 3. CAFE and CAFE+ stability:
    # show every seed, not only unstable examples.

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 8),
        sharex=True, sharey=True
    )

    for i, model in enumerate(["cafe", "cafe_plus"]):
        for j, data_id in enumerate(data_ids):

            ax = axes[i, j]

            for seed in seeds:
                y = series(data_id, model, seed, "mse")

                ax.plot(
                    steps, positive(y),
                    label=f"Seed {seed}",
                    linewidth=1.2,
                )

                k = int(np.argmin(y))

                if y[k] > 0:
                    ax.scatter(
                        steps[k], y[k],
                        s=25,
                        zorder=4
                    )

            ax.set_title(f"{labels[model]}: {titles[j]}")
            ax.set_yscale("log")
            ax.set_xlabel("Optimizer updates")
            ax.set_ylabel("MSE")
            ax.grid(alpha=0.2)
            ax.legend()

    fig.suptitle(
        "Long-run stability: all CAFE and CAFE+ seeds"
    )

    fig.tight_layout()
    fig.savefig(
        out / "06_cafe_stability_diagnostics.png",
        dpi=200
    )
    plt.close(fig)

    # 4. First observed threshold crossing.

    crossings = []

    for data_id in data_ids:
        for model in models:
            for seed in seeds:
                for band in ["low", "mid", "high"]:

                    y = series(
                        data_id, model, seed,
                        f"{band}_relative_energy_error"
                    )

                    status, first = first_crossing(y, steps, threshold)

                    crossings.append({
                        "data_id": data_id,
                        "model": model,
                        "seed": seed,
                        "band": band,
                        "threshold": threshold,
                        "first_observed_step": first,
                        "status": status,
                    })

    write_csv(
        out / "band_convergence_steps.csv",
        crossings
    )

    # 5. Best-to-last stability diagnostics.

    diagnostics = []

    for data_id in data_ids:
        for model in models:
            for seed in seeds:

                y = series(data_id, model, seed, "mse")

                k = int(np.argmin(y))

                post_best = y[k:]

                peak_index = k + int(np.argmax(post_best))

                diagnostics.append({
                    "data_id": data_id,
                    "model": model,
                    "seed": seed,
                    "best_step": int(steps[k]),
                    "best_mse": float(y[k]),
                    "last_mse": float(y[-1]),
                    "last_to_best_ratio": (
                        float(y[-1] / y[k])
                        if y[k] > 0 else ""
                    ),
                    "post_best_peak_step": int(steps[peak_index]),
                    "post_best_peak_mse": float(y[peak_index]),
                })

    write_csv(
        out / "best_last_stability.csv",
        diagnostics
    )

    # 6. Resource statistics across both signals.

    resources = []

    for model in models:

        rows = [r for r in summary if r["model"] == model]

        require((len(rows) == 6), 'Validation failed: len(rows) == 6')

        times = np.array([
            float(r["elapsed_time"]) for r in rows
        ])

        allocated = np.array([
            int(r["peak_allocated_bytes"]) / 1024**2
            for r in rows
        ])

        reserved = np.array([
            int(r["peak_reserved_bytes"]) / 1024**2
            for r in rows
        ])

        resources.append({
            "model": model,
            "n_runs": len(rows),
            "trainable_parameters": rows[0]["trainable_parameters"],
            "mean_elapsed_seconds": float(times.mean()),
            "sample_sd_elapsed_seconds": float(times.std(ddof=1)),
            "mean_peak_allocated_mib": float(allocated.mean()),
            "max_peak_allocated_mib": float(allocated.max()),
            "mean_peak_reserved_mib": float(reserved.mean()),
        })

    write_csv(
        out / "resource_statistics.csv",
        resources
    )

    print("\n===== FORMAL TRAJECTORY ANALYSIS SUMMARY =====")
    print("History records:", len(history))
    print("Convergence records:", len(crossings))
    print("Stability records:", len(diagnostics))
    print("Resource statistics:", len(resources))
    print("Figures:", len(list(out.glob("*.png"))))
    print("Output:", out)

    require((len(crossings) == 90), 'Validation failed: len(crossings) == 90')
    require((len(diagnostics) == 30), 'Validation failed: len(diagnostics) == 30')
    require((len(resources) == 5), 'Validation failed: len(resources) == 5')
    require((len(list(out.glob("*.png"))) == 3), "Validation failed: len(list(out.glob('*.png'))) == 3")

    print("\nF10.5.6 FORMAL TRAJECTORY ANALYSIS: PASSED")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True,
                        help="Original training checkout with the frozen inputs")
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New output directory; existing directories are rejected")
    args = parser.parse_args()
    analyze(args.project_root.resolve(), args.params.resolve(), args.history.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
