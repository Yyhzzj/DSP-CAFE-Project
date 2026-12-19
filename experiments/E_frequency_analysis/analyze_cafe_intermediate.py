
"""E8.1: extract and analyze official CAFE+ layer spectra.

No modification to upstream CAFE.
No additional model training.
"""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from models import build_model
from training_config import seed_everything


ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "results" / "smoke" / (
    "20261219-072132Z_smoke_signal_official_cafe_"
    "mix_mse_s42_E6_1_pilot_mix_5406a94d"
)

OUT = ROOT / "results" / "smoke" / (
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    + "_E8_1_intermediate_spectra_"
    + uuid4().hex[:8]
)

FS = 1024.0
SEED = 42

LAYER_NAMES = (
    "encoder_rff",
    "encoder_cheb",
    "encoded",
    "branch_0",
    "branch_1",
    "branch_2",
    "mult_block",
    "backbone",
    "output",
)


def build_from_config(config):

    return build_model(
        config["name"],
        config["params"],
        input_dim=config["input_dim"],
        output_dim=config["output_dim"],
    ).cpu().eval()


@torch.no_grad()
def extract_features(model, coords):

    network = model.network

    features = {}
    handles = []

    def capture(name):

        def hook(module, inputs, output):

            features[name] = (
                output.detach().cpu().clone()
            )

        return hook

    def capture_encoded(module, inputs):

        features["encoded"] = (
            inputs[0].detach().cpu().clone()
        )

    modules = {
        "encoder_rff": network.encoder_rff,
        "encoder_cheb": network.encoder_cheb,
        "branch_0": network.mult_block.branches[0],
        "branch_1": network.mult_block.branches[1],
        "branch_2": network.mult_block.branches[2],
        "mult_block": network.mult_block,
        "backbone": network.backbone,
        "output": network.out_linear,
    }

    try:

        for name, module in modules.items():

            handle = module.register_forward_hook(
                capture(name)
            )

            handles.append(handle)

        handles.append(
            network.mult_block.register_forward_pre_hook(
                capture_encoded
            )
        )

        prediction = model(coords)

    finally:

        for handle in handles:
            handle.remove()

    # Check captured concatenation.
    encoded_reference = torch.cat(
        [
            features["encoder_rff"],
            features["encoder_cheb"],
        ],
        dim=-1,
    )

    torch.testing.assert_close(
        features["encoded"],
        encoded_reference,
        rtol=0,
        atol=0,
    )

    # Check actual Hadamard operation.
    product_reference = (
        features["branch_0"]
        * features["branch_1"]
        * features["branch_2"]
    )

    torch.testing.assert_close(
        features["mult_block"],
        product_reference,
        rtol=0,
        atol=0,
    )

    # Check captured output.
    torch.testing.assert_close(
        features["output"].squeeze(0),
        prediction,
        rtol=0,
        atol=0,
    )

    assert set(features) == set(LAYER_NAMES)

    for name, value in features.items():

        assert value.ndim == 3, name
        assert value.shape[0] == 1, name
        assert value.shape[1] == len(coords), name
        assert torch.isfinite(value).all(), name

    return features, prediction


def feature_spectrum(feature):

    # [1,N,C] -> [N,C]
    z = (
        feature.squeeze(0)
        .numpy()
        .astype(np.float64)
    )

    n, channels = z.shape

    spectrum = np.fft.rfft(
        z,
        axis=0,
        norm="ortho",
    )

    frequencies = np.fft.rfftfreq(
        n,
        d=1.0 / FS,
    )

    # Average energy across channels, then fold
    # the negative-frequency energy into positive bins.
    power = np.mean(
        np.abs(spectrum) ** 2,
        axis=1,
    )

    if n % 2 == 0:
        power[1:-1] *= 2
    else:
        power[1:] *= 2

    total_power = float(power.sum())

    time_mean_square = float(
        np.mean(z ** 2)
    )

    frequency_mean_square = total_power / n

    np.testing.assert_allclose(
        time_mean_square,
        frequency_mean_square,
        rtol=1e-10,
        atol=1e-12,
    )

    normalized_power = (
        power / total_power
        if total_power > 0
        else np.zeros_like(power)
    )

    low = frequencies < 10.0

    mid = (
        (frequencies >= 10.0)
        & (frequencies < 25.0)
    )

    high = frequencies >= 25.0

    statistics = {
        "channels": channels,
        "feature_mean_square": time_mean_square,
        "dc_share": float(normalized_power[0]),
        "low_energy_share": float(
            normalized_power[low].sum()
        ),
        "mid_energy_share": float(
            normalized_power[mid].sum()
        ),
        "high_energy_share": float(
            normalized_power[high].sum()
        ),
        "parseval_error": abs(
            time_mean_square
            - frequency_mean_square
        ),
    }

    return frequencies, normalized_power, statistics


def main():

    OUT.mkdir(parents=True, exist_ok=False)

    checkpoint = torch.load(
        SOURCE / "last_model.pth",
        map_location="cpu",
        weights_only=True,
    )

    saved = torch.load(
        SOURCE / "last_prediction.pt",
        map_location="cpu",
        weights_only=True,
    )

    coords = saved["coords"]
    target = saved["target"]

    config = checkpoint["model_config"]

    assert config["name"] == "official_cafe"
    assert checkpoint["seed"] == SEED

    # 1. Reconstruct the initial model.
    seed_everything(SEED)

    initial_model = build_from_config(config)

    # 2. Reload the trained model.
    trained_model = build_from_config(config)

    trained_model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    # 3. Verify the frozen Fourier frequency matrix.
    initial_b = initial_model.network.encoder_rff.B
    trained_b = trained_model.network.encoder_rff.B

    torch.testing.assert_close(
        initial_b,
        trained_b,
        rtol=0,
        atol=0,
    )

    print("Frozen RFF matrix: PASS")

    # 4. Extract actual intermediate results.
    initial_features, initial_prediction = extract_features(
        initial_model,
        coords,
    )

    trained_features, trained_prediction = extract_features(
        trained_model,
        coords,
    )

    print("Feature extraction and Hadamard identity: PASS")

    # Fixed encoders must produce identical features.
    for name in ("encoder_rff", "encoder_cheb", "encoded"):

        torch.testing.assert_close(
            initial_features[name],
            trained_features[name],
            rtol=0,
            atol=0,
        )

    print("Fixed encoder consistency: PASS")

    # 5. Verify the reconstructed initial state and
    # the CPU-reloaded trained prediction.
    initial_mse = float(
        (
            initial_prediction.double()
            - target.double()
        ).square().mean()
    )

    trained_mse = float(
        (
            trained_prediction.double()
            - target.double()
        ).square().mean()
    )

    pilot_summary = json.loads(
        (SOURCE / "pilot_summary.json").read_text(
            encoding="utf-8"
        )
    )

    expected_initial_mse = pilot_summary["initial_mse"]

    assert abs(
        initial_mse - expected_initial_mse
    ) < 1e-5, "Initial reconstruction mismatch"

    reload_error = float(
        (
            trained_prediction
            - saved["prediction"]
        ).abs().max()
    )

    # Different CPU/CUDA floating-point kernels
    # need not produce bitwise-identical outputs.
    assert reload_error < 5e-4, (
        "Reloaded prediction differs from saved prediction"
    )

    print("Initial and trained state verification: PASS")

    # 6. Compute layer spectra.
    rows = []
    spectral_curves = {}
    raw_features = {}

    for state, features in (
        ("initial", initial_features),
        ("trained", trained_features),
    ):

        for name in LAYER_NAMES:

            z = features[name]

            frequencies, spectrum, stats = (
                feature_spectrum(z)
            )

            rows.append({
                "state": state,
                "layer": name,
                **stats,
            })

            key = f"{state}_{name}"

            spectral_curves[key] = spectrum

            raw_features[key] = (
                z.squeeze(0).numpy()
            )

            print(
                f"{state:7s} | "
                f"{name:13s} | "
                f"shape={str(tuple(z.shape)):16s} | "
                f"low={stats['low_energy_share']:.6f} | "
                f"mid={stats['mid_energy_share']:.6f} | "
                f"high={stats['high_energy_share']:.6f} | "
                f"DC={stats['dc_share']:.6f}"
            )

    # 7. Plot all nine actual network layers.
    fig, axes = plt.subplots(
        3, 3,
        figsize=(15, 10),
    )

    for name, ax in zip(LAYER_NAMES, axes.flat):

        for state, color in (
            ("initial", "tab:blue"),
            ("trained", "tab:orange"),
        ):

            spectrum = spectral_curves[
                f"{state}_{name}"
            ]

            # Floor used only in the log-scale figure.
            ax.semilogy(
                frequencies,
                np.maximum(spectrum, 1e-18),
                color=color,
                label=state,
                alpha=0.85,
                linewidth=1.0,
            )

        ax.set_title(name)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Normalized spectral energy")

        ax.set_ylim(1e-16, 1.0)

        ax.axvline(
            10.0,
            color="gray",
            linestyle="--",
            alpha=0.4,
        )

        ax.axvline(
            25.0,
            color="gray",
            linestyle="--",
            alpha=0.4,
        )

        ax.grid(alpha=0.2)
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUT / "intermediate_spectra.png",
        dpi=200,
    )

    plt.close(fig)

    # 8. Record results and reproducible features.
    with (OUT / "layer_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    np.savez_compressed(
        OUT / "intermediate_features.npz",
        **raw_features,
    )

    np.savez_compressed(
        OUT / "spectral_curves.npz",
        frequencies=frequencies,
        **spectral_curves,
    )

    summary = {
        "experiment": "E8_1_intermediate_spectra",
        "status": "PASSED",
        "source_run": SOURCE.name,
        "checkpoint_step": checkpoint["step"],
        "initial_state": "seed_reconstructed",
        "sample_rate_hz": FS,
        "seed": SEED,
        "device": "cpu",
        "initial_mse": initial_mse,
        "reference_initial_mse": expected_initial_mse,
        "trained_mse": trained_mse,
        "cpu_reload_max_abs_error": reload_error,
        "fixed_rff_matrix_verified": True,
        "fixed_encoders_verified": True,
        "hadamard_identity_verified": True,
        "layers": rows,
    }

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nInitial MSE:", initial_mse)
    print("Trained MSE:", trained_mse)
    print("CPU reload max abs error:", reload_error)
    print("Output directory:", OUT)
    print("\nE8.1 INTERMEDIATE SPECTRA: PASSED")


if __name__ == "__main__":
    main()
