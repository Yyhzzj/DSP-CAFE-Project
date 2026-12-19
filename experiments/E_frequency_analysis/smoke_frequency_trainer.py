
"""E5: isolated integration smoke test for frequency metrics.

The shared Trainer, configuration validator and model
registry are reused without modifying their source files.
"""
import argparse

from experiments.E_frequency_analysis.e5_data_replay import (
    E5_DATA_IDS,
    E5_BOUNDARIES,
    save_replay_files,
    replay_saved_inputs,
    load_replay_boundaries,
)

import csv
import json
import math

import torch
from torch import nn

from datasets import make_1d_coordinates, make_2d_grid
from metrics.frequency_metrics import (
    compute_frequency_metrics,
)
from models import build_model
from trainer import Trainer
from training_config import (
    seed_everything,
    validate_config,
)


BANDS = ("low", "mid", "high")


class FrequencyTrainer(Trainer):
    """Temporary smoke-test adapter for frequency evaluation."""

    def __init__(
        self,
        *args,
        frequency_boundaries,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.frequency_boundaries = tuple(
            frequency_boundaries
        )

    def _start_run(self, device):

        path, summary = super()._start_run(device)

        # Keep the original shared configuration schema
        # unchanged. Record temporary frequency settings
        # in a separate sidecar configuration.
        frequency_config = {
            "task_type": self.task,
            "boundaries": list(
                self.frequency_boundaries
            ),
            "boundary_unit": (
                "Hz"
                if self.task == "signal"
                else "normalized_radial_frequency"
            ),
            "fft_norm": "ortho",
            "spectrum": "full_complex",
            "fftshift": False,
            "relative_energy_tol": 1e-12,
        }

        (path / "frequency_config.json").write_text(
            json.dumps(frequency_config, indent=2),
            encoding="utf-8",
        )

        summary["frequency_config"] = frequency_config

        return path, summary

    @torch.no_grad()
    def _measure(self, coords, target):

        # Reuse the existing shared evaluation procedure.
        metrics, prediction = super()._measure(
            coords, target
        )

        # Extend its output with the frequency metrics.
        frequency_metrics = compute_frequency_metrics(
            prediction,
            target,
            task_type=self.task,
            sample_rate_hz=self.data.get(
                "sample_rate_hz"
            ),
            grid_shape=self.data.get("grid_shape"),
            normalize=self.data.get(
                "normalize", False
            ),
            boundaries=self.frequency_boundaries,
        )

        metrics.update(frequency_metrics)

        return metrics, prediction


def make_config(task_type):

    signal = task_type == "signal"

    data = (
        {
            "data_id": "mix",
            "n": 1024,
            "sample_rate_hz": 1024.0,
        }
        if signal
        else {
            "data_id": "synthetic_rgb",
            "data_path": None,
            "grid_shape": [16, 24],
            "normalize": True,
        }
    )

    return {
        "experiment": {
            "kind": "smoke",
            "experiment_name": "E5_frequency_integration",
            "seed": 42,
            "task_type": task_type,
        },
        "data": data,
        "model": {
            "name": "tiny_mlp",
            "input_dim": 1 if signal else 2,
            "output_dim": 1 if signal else 3,
            "params": {
                "hidden_features": 64,
            },
        },
        "training": {
            "num_steps": 20,
            "learning_rate": 0.001,
            "optimizer": "adam",
            "weight_decay": 0.0,
            "scheduler": None,
            "grad_clip": None,
            "log_interval": 5,
        },
        "loss": {
            "name": "mse",
            "params": {},
        },
        "evaluation": {
            "metrics": ["mse", "psnr"],
            "reference_peak": None,
        },
        "output": {
            "root": "results",
            "save_checkpoint": True,
            "save_images": not signal,
        },
        "device": {
            "device": "cpu",
        },
    }


def make_signal():

    coords, t = make_1d_coordinates(
        n=1024,
        sample_rate_hz=1024.0,
    )

    target = (
        torch.sin(2 * math.pi * 3 * t)
        + 0.5 * torch.sin(2 * math.pi * 15 * t)
        + 0.3 * torch.sin(2 * math.pi * 40 * t)
    ).to(torch.float32)

    return coords, target


def make_image():

    h, w = 16, 24

    coords = make_2d_grid((h, w))

    # Construct synthetic RGB using the shared coordinate
    # grid. Values remain inside [-1,1].
    first_axis = coords[:, 0]
    second_axis = coords[:, 1]

    red = 0.6 * first_axis

    green = 0.6 * second_axis

    blue = (
        0.4
        * torch.sin(5 * math.pi * first_axis)
        * torch.cos(3 * math.pi * second_axis)
    )

    target = torch.stack(
        (red, green, blue),
        dim=-1,
    ).to(torch.float32)

    return coords, target


def check_history(history):

    expected_steps = [0, 5, 10, 15, 20]

    assert [
        row["step"] for row in history
    ] == expected_steps, "Incorrect evaluation checkpoints"

    for row in history:

        # The shared basic metric must match the
        # frequency-domain metric.
        assert math.isclose(
            row["mse"],
            row["frequency_mse"],
            rel_tol=1e-6,
            abs_tol=1e-10,
        ), "Frequency MSE differs from shared MSE"

        contribution = sum(
            row[f"{band}_mse_contribution"]
            for band in BANDS
        )

        assert math.isclose(
            contribution,
            row["frequency_mse"],
            rel_tol=1e-9,
            abs_tol=1e-10,
        ), "Band MSE contributions do not sum correctly"

        assert row["parseval_error"] < 1e-10

        if row["frequency_mse"] > 0:

            shares = sum(
                row[f"{band}_error_share"]
                for band in BANDS
            )

            assert abs(shares - 1.0) < 1e-9

        for band in BANDS:
            assert row[f"{band}_freq_error"] is not None


def check_saved_files(path):

    required = (
        "config.yaml",
        "frequency_config.json",
        "data_recipe.json",
        "replay_reference.pt",
        "environment.json",
        "metrics.csv",
        "summary.json",
        "best_model.pth",
        "last_model.pth",
    )

    for file_name in required:
        assert (path / file_name).is_file(), (
            f"Missing output file: {file_name}"
        )

    with (path / "metrics.csv").open(
        encoding="utf-8"
    ) as stream:

        reader = csv.DictReader(stream)

        rows = list(reader)

        assert len(rows) == 5

        for field in (
            "frequency_mse",
            "parseval_error",
            "low_freq_error",
            "mid_freq_error",
            "high_freq_error",
            "low_mse_contribution",
            "mid_mse_contribution",
            "high_mse_contribution",
        ):
            assert field in reader.fieldnames, (
                f"Missing CSV field: {field}"
            )

    summary = json.loads(
        (path / "summary.json").read_text(
            encoding="utf-8"
        )
    )

    assert summary["status"] == "completed"

    assert "frequency_mse" in summary["final"]
    assert "frequency_mse" in summary["best"]
    assert "frequency_config" in summary

    print("Saved files and CSV schema: PASS")


def run_task(
    task_type,
    *,
    config=None,
    replay_inputs=None,
    frequency_boundaries=None,
):

    if config is None:

        config = make_config(task_type)

        # Only E5 uses the custom data IDs.
        # Other experiments retain existing defaults.
        config["data"]["data_id"] = (
            E5_DATA_IDS[task_type]
        )

    if config["experiment"]["task_type"] != task_type:
        raise ValueError("Task type mismatch")

    if config["data"]["data_id"] != E5_DATA_IDS[task_type]:
        raise ValueError("Invalid E5 data ID")

    validate_config(config)

    seed_everything(config["experiment"]["seed"])

    model_cfg = config["model"]

    model = build_model(
        model_cfg["name"],
        model_cfg["params"],
        model_cfg["input_dim"],
        model_cfg["output_dim"],
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
    )

    if replay_inputs is not None:

        coords, target = replay_inputs

    elif task_type == "signal":

        coords, target = make_signal()

    elif task_type == "image":

        coords, target = make_image()

    else:

        raise ValueError("Unknown task type")

    boundaries = (
        frequency_boundaries
        if frequency_boundaries is not None
        else E5_BOUNDARIES[task_type]
    )

    # Capture the actual inputs before training.
    reference_coords = (
        coords.detach().cpu().clone()
    )

    reference_target = (
        target.detach().cpu().clone()
    )

    trainer = FrequencyTrainer(
        model=model,
        optimizer=optimizer,
        criterion=nn.MSELoss(),
        config=config,
        frequency_boundaries=boundaries,
    )

    history = trainer.fit(coords, target)

    # Save the original training inputs, not a later
    # approximation of them.
    save_replay_files(
        trainer.output_dir,
        config,
        reference_coords,
        reference_target,
    )

    check_history(history)
    check_saved_files(trainer.output_dir)

    # Verify replay using files read back from disk.
    replay_saved_inputs(trainer.output_dir)

    if task_type == "image":

        for name in (
            "reconstruction.png",
            "residual.png",
        ):

            assert (
                trainer.output_dir / name
            ).is_file()

    print(f"\n[{task_type.upper()}]")

    for row in history:

        print(
            f"step={row['step']:2d} | "
            f"MSE={row['mse']:.8f} | "
            f"freq_MSE={row['frequency_mse']:.8f} | "
            f"low={row['low_mse_contribution']:.8f} | "
            f"mid={row['mid_mse_contribution']:.8f} | "
            f"high={row['high_mse_contribution']:.8f} | "
            f"Parseval={row['parseval_error']:.2e}"
        )

    print(f"Output: {trainer.output_dir}")

    print(
        f"{task_type.upper()} INTEGRATION: PASSED"
    )


def main():

    parser = argparse.ArgumentParser(
        description="E5 frequency integration smoke test"
    )

    parser.add_argument(
        "--replay",
        type=str,
        default=None,
        help="Replay an existing E5 run directory",
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify saved input replay without training",
    )

    args = parser.parse_args()

    if args.verify_only and args.replay is None:

        parser.error(
            "--verify-only requires --replay"
        )

    if args.replay is not None:

        config, coords, target = (
            replay_saved_inputs(args.replay)
        )

        task_type = (
            config["experiment"]["task_type"]
        )

        boundaries = load_replay_boundaries(
            args.replay,
            task_type,
        )

        if args.verify_only:

            print("E5 DATA REPLAY: PASSED")
            return

        run_task(
            task_type,
            config=config,
            replay_inputs=(coords, target),
            frequency_boundaries=boundaries,
        )

        print("E5 TRAINING REPLAY: PASSED")
        return

    run_task("signal")
    run_task("image")

    print("\n" + "=" * 60)
    print("E5 FREQUENCY INTEGRATION SMOKE: PASSED")
    print("=" * 60)

if __name__ == "__main__":
    main()
