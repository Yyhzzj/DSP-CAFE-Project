"""E6.3: equal-energy mixed-frequency fitting experiment.

Exploratory control experiment to reduce the influence
of unequal target-frequency amplitudes.
"""

import json
import math
from pathlib import Path

import torch
from torch import nn

from models import build_model
from training_config import (
    seed_everything,
    validate_config,
)

from experiments.E_frequency_analysis.smoke_frequency_trainer import (
    FrequencyTrainer,
    make_config,
    make_signal,
)


SEED = 42
STEPS = 500
LOG_INTERVAL = 50
LEARNING_RATE = 0.001

DEVICE = "cuda"

MODEL_SPECS = {
    "tiny_mlp": {
        "hidden_features": 64,
    },
    "official_cafe": {
        "hidden_features": 236,
        "rff_mapping_size": 88,
        "rff_scale": 30.0,
        "cheb_order": 30,
        "num_branches": 3,
        "hidden_layers": 1,
    },
}


def run_model(name, params,signal_kind="mix"):

    print("\n" + "=" * 65)
    print(f"Model: {name}")
    print("=" * 65)

    config = make_config("signal")

    config["experiment"].update({
        "kind": "smoke",
        "experiment_name": "E6_1_pilot_mix",
        "seed": SEED,
    })

    config["model"] = {
        "name": name,
        "input_dim": 1,
        "output_dim": 1,
        "params": params.copy(),
    }

    config["training"].update({
        "num_steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "optimizer": "adam",
        "weight_decay": 0.0,
        "scheduler": None,
        "grad_clip": None,
        "log_interval": LOG_INTERVAL,
    })

    config["device"]["device"] = DEVICE
    config["output"]["save_images"] = False

    if signal_kind == "equal":
        config["data"]["data_id"] = "mix_equal_energy"
        config["experiment"]["experiment_name"] = (
            "E6_3_pilot_equal_energy"
    )

    validate_config(config)

    seed_everything(SEED)

    if signal_kind == "mix":
        coords, target = make_signal()
    elif signal_kind == "equal":
        coords, target = make_equal_energy_signal()
    else:
        raise ValueError("Unknown signal kind")

    coords = coords.to(DEVICE)
    target = target.to(DEVICE)

    model = build_model(
        name,
        params,
        input_dim=1,
        output_dim=1,
    ).to(DEVICE)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Device: {DEVICE}")
    print(f"Trainable parameters: {parameter_count}")
    print(f"Coordinate shape: {tuple(coords.shape)}")
    print(f"Target shape: {tuple(target.shape)}")

    # Forward preflight.
    model.eval()

    with torch.no_grad():
        prediction = model(coords)

    assert prediction.shape == target.shape
    assert prediction.dtype == target.dtype
    assert prediction.device == target.device
    assert torch.isfinite(prediction).all()

    print("1D forward preflight: PASSED")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    trainer = FrequencyTrainer(
        model=model,
        optimizer=optimizer,
        criterion=nn.MSELoss(),
        config=config,
        frequency_boundaries=(10.0, 25.0),
    )

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = trainer.fit(coords, target)

    peak_memory_mib = (
        torch.cuda.max_memory_allocated()
        / 1024**2
        if DEVICE == "cuda"
        else None
    )

    expected_steps = list(
        range(0, STEPS + 1, LOG_INTERVAL)
    )

    assert [
        row["step"] for row in history
    ] == expected_steps

    for row in history:

        contributions = sum(
            row[f"{band}_mse_contribution"]
            for band in ("low", "mid", "high")
        )

        assert math.isclose(
            row["frequency_mse"],
            row["mse"],
            rel_tol=1e-6,
            abs_tol=1e-10,
        )

        assert math.isclose(
            contributions,
            row["frequency_mse"],
            rel_tol=1e-9,
            abs_tol=1e-10,
        )

    print("\nTraining results:")

    for row in history:

        print(
            f"step={row['step']:4d} | "
            f"MSE={row['mse']:.8f} | "
            f"low={row['low_mse_contribution']:.8f} | "
            f"mid={row['mid_mse_contribution']:.8f} | "
            f"high={row['high_mse_contribution']:.8f}"
        )

    initial = history[0]
    final = history[-1]

    reductions = {}

    for band in ("low", "mid", "high"):

        key = f"{band}_mse_contribution"

        start_value = initial[key]
        final_value = final[key]

        reductions[band] = (
            (1 - final_value / start_value) * 100
            if start_value > 0
            else None
        )

    # Save final and best predictions for later
    # target-frequency recovery analysis.
    for checkpoint_name in (
        "best_model.pth",
        "last_model.pth",
    ):

        checkpoint = torch.load(
            trainer.output_dir / checkpoint_name,
            map_location=DEVICE,
            weights_only=True,
        )

        model.load_state_dict(checkpoint["model"])
        model.eval()

        with torch.no_grad():
            prediction = model(coords)

        name_prefix = checkpoint_name.split("_")[0]

        torch.save(
            {
                "coords": coords.detach().cpu(),
                "target": target.detach().cpu(),
                "prediction": prediction.detach().cpu(),
                "step": checkpoint["step"],
                "sample_rate_hz": 1024.0,
            },
            trainer.output_dir
            / f"{name_prefix}_prediction.pt",
        )

    summary = {
        "experiment": config["experiment"]["experiment_name"],
        "signal_kind": signal_kind,
        "status": "PASSED",
        "experiment_role": "exploratory_smoke",
        "model": name,
        "seed": SEED,
        "parameter_count": parameter_count,
        "initial_mse": initial["mse"],
        "final_mse": final["mse"],
        "best_mse": min(
            row["mse"] for row in history
        ),
        "initial_band_mse": {
            band: initial[f"{band}_mse_contribution"]
            for band in ("low", "mid", "high")
        },
        "final_band_mse": {
            band: final[f"{band}_mse_contribution"]
            for band in ("low", "mid", "high")
        },
        "band_error_reduction_percent": reductions,
        "peak_memory_mib": peak_memory_mib,
        "training_elapsed_seconds": final["elapsed_time"],
        "result_path": str(trainer.output_dir),
    }

    (
        trainer.output_dir / "pilot_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nPilot summary:")
    print(json.dumps(summary, indent=2))

    return summary

def make_equal_energy_signal():

    from datasets import make_1d_coordinates

    coords, t = make_1d_coordinates(
        n=1024,
        sample_rate_hz=1024.0,
    )

    amplitude = math.sqrt(1.34 / 3.0)

    target = amplitude * (
        torch.sin(2 * math.pi * 3 * t)
        + torch.sin(2 * math.pi * 15 * t)
        + torch.sin(2 * math.pi * 40 * t)
    )

    target = target.to(torch.float32)

    assert abs(
        target.double().square().mean().item() - 0.67
    ) < 1e-6

    return coords, target


def main():

    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    summaries = []

    for name, params in MODEL_SPECS.items():

        summary = run_model(
            name,
            params,
            signal_kind="equal",
        )
        summaries.append(summary)

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    print("\n" + "=" * 65)
    print("E6.3 EQUAL-ENERGY PILOT COMPARISON")
    print("=" * 65)

    print(json.dumps(summaries, indent=2))

    print("\nE6.3: PASSED")


if __name__ == "__main__":
    main()
