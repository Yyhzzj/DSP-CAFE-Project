"""Plot independently aggregated 1D spectral analysis results."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from signal_data import SIGNAL_SPECS


MODELS = {
    "mlp": "MLP",
    "rff": "RFF",
    "rff_chebyshev": "RFF-Chebyshev",
    "cafe": "CAFE",
    "cafe_plus": "CAFE+",
}

DATASETS = {
    "signal_low_3hz_v1": "Low-frequency signal",
    "signal_mix_3_15_40hz_v1": "Mixed-frequency signal",
}

COLORS = {
    "mlp": "#2563eb",
    "rff": "#ea580c",
    "rff_chebyshev": "#16a34a",
    "cafe": "#dc2626",
    "cafe_plus": "#9333ea",
}


def read_csv(path):

    with Path(path).open(
        encoding="utf-8-sig",
        newline="",
    ) as f:

        return list(csv.DictReader(f))


def build_index(rows, fields):

    index = {}

    for row in rows:

        key = tuple(row[field] for field in fields)

        if key in index:
            raise ValueError(f"Duplicate plot record: {key}")

        index[key] = row

    return index


def read_stat(row):

    raw_mean = row["mean"]
    raw_sd = row["sample_sd"]

    n_valid = int(row["n_valid"])
    n_expected = int(row["n_expected"])

    if n_valid < 0 or n_valid > n_expected:
        raise ValueError("Invalid sample count")

    if not raw_mean:

        if n_valid != 0:
            raise ValueError("Missing mean with valid samples")

        return None, None, n_valid, n_expected

    value = float(raw_mean)

    sd = None if raw_sd == "" else float(raw_sd)

    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid mean")

    if n_valid < 2 and sd is not None:
        raise ValueError("SD requires at least two samples")

    if n_valid >= 2 and sd is None:
        raise ValueError("Missing sample SD")

    if sd is not None:

        if not math.isfinite(sd) or sd < 0:
            raise ValueError("Invalid sample SD")

    return value, sd, n_valid, n_expected


def draw_point(
    ax,
    position,
    row,
    *,
    color,
    marker="o",
    label=None,
):

    value, sd, n, expected = read_stat(row)

    if value is None or value == 0:

        # Do not invent a tiny positive value for a log axis.
        note = "NA" if value is None else "0"

        ax.text(
            position,
            0.04,
            note,
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=8,
            color=color,
        )

        return

    if sd is None:

        ax.scatter(
            position,
            value,
            color=color,
            marker=marker,
            label=label,
            zorder=3,
        )

    else:

        # A log axis cannot represent nonpositive lower bounds.
        # In that case display the upper SD only and mark with *.
        lower = sd if value - sd > 0 else 0.0

        ax.errorbar(
            position,
            value,
            yerr=[[lower], [sd]],
            color=color,
            fmt=marker,
            capsize=3,
            label=label,
            zorder=3,
        )

        if value - sd <= 0:
            ax.annotate(
                "*",
                (position, value),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=9,
            )

    if n != expected:

        ax.annotate(
            f"n={n}/{expected}",
            (position, value),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )


def finish_axis(ax, title, ylabel):

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_yscale("log")
    ax.grid(alpha=0.25)

    ax.set_xticks(
        range(len(MODELS)),
        list(MODELS.values()),
        rotation=20,
        ha="right",
    )


def save_figure(fig, path):

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", path)


def overall_mse(run_index, checkpoint, output_dir, subtitle):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
        sharey=True,
        layout="constrained",
    )

    for ax, (data_id, title) in zip(axes, DATASETS.items()):

        for i, model in enumerate(MODELS):

            row = run_index[
                (model, data_id, checkpoint, "mse")
            ]

            draw_point(
                ax,
                i,
                row,
                color=COLORS[model],
            )

        finish_axis(ax, title, "MSE")

    fig.suptitle(
        "Final checkpoint: overall MSE\n" + subtitle
        if checkpoint == "last"
        else "Best checkpoint: overall MSE\n" + subtitle
    )

    save_figure(
        fig,
        output_dir / "01_model_mse_statistics.png",
    )


def residual_decomposition(
    run_index,
    checkpoint,
    output_dir,
    subtitle,
):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5),
        sharey=True,
        layout="constrained",
    )

    components = (
        (
            "target_frequency_mse_contribution",
            "Target frequencies",
            "#d97706",
            "o",
            -0.13,
        ),
        (
            "off_target_mse_contribution",
            "Non-target frequencies",
            "#0d9488",
            "s",
            0.13,
        ),
    )

    for ax, (data_id, title) in zip(axes, DATASETS.items()):

        for metric, label, color, marker, offset in components:

            for i, model in enumerate(MODELS):

                row = run_index[
                    (model, data_id, checkpoint, metric)
                ]

                draw_point(
                    ax,
                    i + offset,
                    row,
                    color=color,
                    marker=marker,
                    label=label if i == 0 else None,
                )

        finish_axis(
            ax,
            title,
            "Residual MSE contribution",
        )

        ax.legend()

    fig.suptitle(
        "Target vs non-target frequency residuals\n"
        + subtitle
    )

    save_figure(
        fig,
        output_dir / "02_residual_decomposition.png",
    )


def frequency_recovery(
    freq_index,
    checkpoint,
    output_dir,
    subtitle,
):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9),
        layout="constrained",
    )

    selected_metrics = (
        ("amplitude_relative_error", "Relative amplitude error"),
        ("phase_error_rad", "Absolute phase error (rad)"),
    )

    styles = (
        ("o", "#2563eb", -0.18),
        ("s", "#d97706", 0.0),
        ("^", "#0d9488", 0.18),
    )

    for i, (data_id, title) in enumerate(DATASETS.items()):

        frequencies = [
            float(component[0])
            for component in SIGNAL_SPECS[data_id]
        ]

        for j, (metric, ylabel) in enumerate(selected_metrics):

            ax = axes[i, j]

            for f, (marker, color, offset) in zip(
                frequencies,
                styles,
            ):

                for k, model in enumerate(MODELS):

                    row = freq_index[
                        (
                            model,
                            data_id,
                            checkpoint,
                            str(f),
                            metric,
                        )
                    ]

                    draw_point(
                        ax,
                        k + offset,
                        row,
                        marker=marker,
                        color=color,
                        label=f"{f:g} Hz" if k == 0 else None,
                    )

            finish_axis(
                ax,
                title,
                ylabel,
            )

            ax.legend()

    fig.suptitle(
        "Target-frequency amplitude and phase recovery\n"
        + subtitle
    )

    save_figure(
        fig,
        output_dir / "03_target_frequency_recovery.png",
    )


def plot_all(input_dir, output_dir, *, kind, checkpoint):

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if output_dir.exists():
        raise FileExistsError(output_dir)

    run_rows = read_csv(
        input_dir / "group_statistics.csv"
    )

    freq_rows = read_csv(
        input_dir / "frequency_statistics.csv"
    )

    if not run_rows or not freq_rows:
        raise ValueError("Empty input statistics")

    for row in run_rows + freq_rows:

        if row["kind"] != kind:
            raise ValueError("Pilot/formal statistics mismatch")

    run_index = build_index(
        run_rows,
        ("model", "data_id", "checkpoint", "metric"),
    )

    for row in freq_rows:
        row["frequency_hz"] = str(
            float(row["frequency_hz"])
        )

    freq_index = build_index(
        freq_rows,
        (
            "model",
            "data_id",
            "checkpoint",
            "frequency_hz",
            "metric",
        ),
    )

    output_dir.mkdir(parents=True)

    subtitle = (
        f"{kind}, checkpoint={checkpoint}; mean +/- sample SD"
        "\nNo SD for n<2; 0/NA marked separately"
        "\n* upper SD only when lower bound is nonpositive"
    )

    overall_mse(
        run_index,
        checkpoint,
        output_dir,
        subtitle,
    )

    residual_decomposition(
        run_index,
        checkpoint,
        output_dir,
        subtitle,
    )

    frequency_recovery(
        freq_index,
        checkpoint,
        output_dir,
        subtitle,
    )

    print("\nF8.6.2 SPECTRAL PLOTTING: PASSED")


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
        "--checkpoint",
        choices=("best", "last"),
        required=True,
    )

    args = parser.parse_args()

    plot_all(
        args.input_dir,
        args.output_dir,
        kind=args.kind,
        checkpoint=args.checkpoint,
    )


if __name__ == "__main__":
    main()
