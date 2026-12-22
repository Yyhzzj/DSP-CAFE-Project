"""Replay saved 1D checkpoints and analyze spectral recovery.

Only forward inference is performed. Existing runs are never modified.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from models import build_model
from signal_data import SIGNAL_SPECS
from train import smoke_data
from training_config import seed_everything

from experiments.E_frequency_analysis.analysis_core import (
    analyze_signal,
)


CHECKPOINT_NAMES = {
    "best": "best_model.pth",
    "last": "last_model.pth",
}

SUMMARY_KEYS = {
    "best": "best",
    "last": "final",
}


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def file_sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def finite_nonnegative(value, name):

    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")

    value = float(value)

    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {name}: {value}")

    return value


def compare_metric(actual, expected, *, rtol, atol):

    actual = finite_nonnegative(actual, "actual metric")
    expected = finite_nonnegative(expected, "recorded metric")

    absolute_difference = abs(actual - expected)

    relative_difference = (
        None if expected == 0
        else absolute_difference / abs(expected)
    )

    relative_pass = (
        absolute_difference <= rtol * abs(expected)
    )

    absolute_pass = absolute_difference <= atol

    return {
        "recorded": expected,
        "replayed": actual,
        "absolute_difference": absolute_difference,
        "relative_difference": relative_difference,
        "relative_tolerance": rtol,
        "absolute_tolerance": atol,
        "relative_pass": relative_pass,
        "absolute_pass": absolute_pass,
        "passed": math.isclose(
            actual,
            expected,
            rel_tol=rtol,
            abs_tol=atol,
        ),
    }


def replay_checkpoint(
    run_dir,
    *,
    checkpoint_kind,
    device,
    phase_min_relative_amplitude,
    mse_rtol,
    mse_atol,
):
    """Return analysis report and full-grid target/prediction arrays."""

    run_dir = Path(run_dir).resolve()

    if checkpoint_kind not in CHECKPOINT_NAMES:
        raise ValueError("Unsupported checkpoint kind")

    mse_rtol = finite_nonnegative(mse_rtol, "mse_rtol")
    mse_atol = finite_nonnegative(mse_atol, "mse_atol")

    device = torch.device(device)

    if device.type not in ("cpu", "cuda"):
        raise ValueError("Replay requires CPU or CUDA")

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    config_path = run_dir / "config.yaml"

    with config_path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    summary = read_json(run_dir / "summary.json")
    environment = read_json(run_dir / "environment.json")

    if cfg["experiment"]["task_type"] != "signal":
        raise ValueError("Only signal runs are supported")

    if cfg["experiment"]["kind"] not in ("pilot", "formal"):
        raise ValueError("Expected a pilot or formal signal run")

    if summary["status"] != "completed":
        raise ValueError("Run is not completed")

    if summary["completed_steps"] != cfg["training"]["num_steps"]:
        raise ValueError("Completed step count mismatch")

    if summary["run_id"] != run_dir.name:
        raise ValueError("Run directory and summary identity differ")

    data_id = cfg["data"]["data_id"]

    if data_id not in SIGNAL_SPECS:
        raise ValueError(f"Unsupported signal: {data_id}")

    if summary["data_id"] != data_id:
        raise ValueError("Summary and config data IDs differ")

    frequencies = [
        component[0]
        for component in SIGNAL_SPECS[data_id]
    ]

    checkpoint_path = (
        run_dir / CHECKPOINT_NAMES[checkpoint_kind]
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    spec = cfg["model"]
    seed = cfg["experiment"]["seed"]

    if checkpoint["model_config"] != spec:
        raise ValueError("Checkpoint model configuration mismatch")

    if checkpoint["seed"] != seed:
        raise ValueError("Checkpoint seed mismatch")

    step = int(checkpoint["step"])

    reference = summary[SUMMARY_KEYS[checkpoint_kind]]

    if step != int(reference["step"]):
        raise ValueError("Checkpoint and summary step mismatch")

    if checkpoint_kind == "last":
        if step != int(summary["completed_steps"]):
            raise ValueError("Last checkpoint step mismatch")

    recorded_metrics = checkpoint["metrics"]

    if int(recorded_metrics["step"]) != step:
        raise ValueError("Checkpoint metrics step mismatch")

    with (run_dir / "metrics.csv").open(
        encoding="utf-8-sig",
        newline="",
    ) as stream:

        history = list(csv.DictReader(stream))

    matching = [
        row for row in history
        if int(row["step"]) == step
    ]

    if len(matching) != 1:
        raise ValueError("Expected exactly one matching log row")

    # Recorded values must agree across the three saved sources.
    for name in ("mse", "frequency_mse"):

        expected = float(recorded_metrics[name])

        for source_value in (
            reference[name],
            matching[0][name],
        ):

            if not math.isclose(
                expected,
                float(source_value),
                rel_tol=1e-10,
                abs_tol=0.0,
            ):
                raise ValueError(
                    f"Recorded metric mismatch: {name}"
                )

    seed_everything(seed)

    # Reuse the same public data-entry path as training.
    coords, target = smoke_data(cfg, device)

    model = build_model(
        spec["name"],
        spec["params"],
        spec["input_dim"],
        spec["output_dim"],
    )

    # Includes frozen RFF matrices and registered buffers.
    model.load_state_dict(checkpoint["model"], strict=True)

    model = model.to(device)
    model.eval()

    with torch.inference_mode():

        prediction = model(coords)

        if prediction.shape != target.shape:
            raise ValueError("Prediction shape mismatch")

        if prediction.dtype != target.dtype:
            raise ValueError("Prediction dtype mismatch")

        if not torch.isfinite(prediction).all():
            raise FloatingPointError("Non-finite prediction")

        replay_mse = float(
            F.mse_loss(prediction, target).item()
        )

    target_array = target.detach().cpu().numpy()
    prediction_array = prediction.detach().cpu().numpy()

    spectrum = analyze_signal(
        prediction_array,
        target_array,
        sample_rate_hz=cfg["data"]["sample_rate_hz"],
        target_frequencies_hz=frequencies,
        phase_min_relative_amplitude=phase_min_relative_amplitude,
    )

    mse_check = compare_metric(
        replay_mse,
        recorded_metrics["mse"],
        rtol=mse_rtol,
        atol=mse_atol,
    )

    frequency_check = compare_metric(
        spectrum["frequency_mse"],
        recorded_metrics["frequency_mse"],
        rtol=mse_rtol,
        atol=mse_atol,
    )

    report = {
        "run_id": summary["run_id"],
        "experiment_kind": cfg["experiment"]["kind"],
        "model": spec["name"],
        "data_id": data_id,
        "seed": seed,
        "checkpoint": checkpoint_kind,
        "checkpoint_step": step,
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "config_sha256": file_sha256(config_path),
        "training_git_commit": summary["git_commit"],
        "training_device": environment["device"],
        "replay_device": str(prediction.device),
        "num_trainable_parameters": sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
        "num_total_parameters": sum(
            p.numel()
            for p in model.parameters()
        ),
        "replay_mse_float32": replay_mse,
        "mse_replay_check": mse_check,
        "frequency_mse_replay_check": frequency_check,
        "replay_passed": bool(
            mse_check["passed"]
            and frequency_check["passed"]
        ),
        "spectral_analysis": spectrum,
    }

    return report, target_array, prediction_array


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--run-dir", required=True)

    parser.add_argument(
        "--checkpoint",
        choices=("best", "last"),
        required=True,
    )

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

    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    output = Path(args.output)

    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {output}"
        )

    report, _, _ = replay_checkpoint(
        args.run_dir,
        checkpoint_kind=args.checkpoint,
        device=args.device,
        phase_min_relative_amplitude=(
            args.phase_min_relative_amplitude
        ),
        mse_rtol=args.mse_rtol,
        mse_atol=args.mse_atol,
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x", encoding="utf-8") as stream:

        json.dump(
            report,
            stream,
            indent=2,
            allow_nan=False,
        )

    print(json.dumps(report, indent=2, allow_nan=False))
    print("\nSaved:", output)

    if not report["replay_passed"]:
        raise SystemExit(
            "F8.4 CHECKPOINT REPLAY: MISMATCH"
        )

    print("\nF8.4 CHECKPOINT REPLAY: PASSED")


if __name__ == "__main__":
    main()
