
"""E6.2: analyze target-frequency recovery without training."""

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


ROOT = Path(__file__).resolve().parents[2]

RUNS = {
    "tiny_mlp": (
        "20261219-073331Z_smoke_signal_tiny_mlp_"
        "mix_equal_energy_mse_s42_"
        "E6_3_pilot_equal_energy_8b5daf6d"
    ),
    "official_cafe": (
        "20261219-073335Z_smoke_signal_official_cafe_"
        "mix_equal_energy_mse_s42_"
        "E6_3_pilot_equal_energy_8fb09bc5"
    ),
}

TARGET_FREQUENCIES = (3.0, 15.0, 40.0)

OUT = ROOT / "results" / "smoke" / (
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    + "_E6_3_equal_energy_spectrum_analysis_"
    + uuid4().hex[:8]
)


def main():

    OUT.mkdir(parents=True, exist_ok=False)

    all_rows = []
    summary = {}

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    for i, (name, run_id) in enumerate(RUNS.items()):

        run = ROOT / "results" / "smoke" / run_id

        data = torch.load(
            run / "last_prediction.pt",
            map_location="cpu",
            weights_only=True,
        )

        target = data["target"].numpy().reshape(-1)
        prediction = data["prediction"].numpy().reshape(-1)

        target = target.astype(np.float64)
        prediction = prediction.astype(np.float64)

        n = len(target)
        fs = float(data["sample_rate_hz"])
        t = np.arange(n) / fs

        frequencies = np.fft.rfftfreq(n, d=1 / fs)

        # Complex Fourier coefficients.
        target_fft = np.fft.rfft(target) / n
        pred_fft = np.fft.rfft(prediction) / n

        target_amp = np.abs(target_fft)
        pred_amp = np.abs(pred_fft)

        if n % 2 == 0:
            target_amp[1:-1] *= 2
            pred_amp[1:-1] *= 2
        else:
            target_amp[1:] *= 2
            pred_amp[1:] *= 2

        rows = []

        for frequency in TARGET_FREQUENCIES:

            k = int(
                np.argmin(
                    np.abs(frequencies - frequency)
                )
            )

            assert abs(frequencies[k] - frequency) < 1e-10

            true_amplitude = float(target_amp[k])
            predicted_amplitude = float(pred_amp[k])

            phase_difference = np.angle(
                pred_fft[k] * target_fft[k].conjugate()
            )

            # Phase is undefined if the predicted
            # coefficient is numerically zero.
            phase_error = (
                float(
                    abs(np.degrees(phase_difference))
                )
                if predicted_amplitude > 1e-12
                else None
            )

            row = {
                "model": name,
                "frequency_hz": frequency,
                "target_amplitude": true_amplitude,
                "predicted_amplitude": predicted_amplitude,
                "amplitude_relative_error": (
                    abs(
                        predicted_amplitude
                        - true_amplitude
                    ) / true_amplitude
                ),
                "phase_error_degrees": phase_error,
                "complex_relative_error": float(
                    abs(pred_fft[k] - target_fft[k])
                    / abs(target_fft[k])
                ),
            }

            rows.append(row)
            all_rows.append(row)

        # Full spectrum for energy decomposition.
        signed_frequencies = np.fft.fftfreq(
            n,
            d=1 / fs,
        )

        residual = prediction - target

        residual_fft = np.fft.fft(
            residual,
            norm="ortho",
        )

        prediction_fft = np.fft.fft(
            prediction,
            norm="ortho",
        )

        target_mask = np.zeros(n, dtype=bool)

        for frequency in TARGET_FREQUENCIES:

            target_mask |= np.isclose(
                np.abs(signed_frequencies),
                frequency,
                atol=1e-10,
                rtol=0,
            )

        target_frequency_error = float(
            np.sum(
                np.abs(residual_fft[target_mask]) ** 2
            ) / n
        )

        off_target_error = float(
            np.sum(
                np.abs(residual_fft[~target_mask]) ** 2
            ) / n
        )

        off_target_prediction_power = float(
            np.sum(
                np.abs(prediction_fft[~target_mask]) ** 2
            ) / n
        )

        mse = float(np.mean(residual ** 2))

        assert abs(
            mse - target_frequency_error - off_target_error
        ) < 1e-10

        summary[name] = {
            "source_run": run_id,
            "checkpoint_step": int(data["step"]),
            "mse": mse,
            "target_frequency_mse_contribution": (
                target_frequency_error
            ),
            "off_target_mse_contribution": off_target_error,
            "off_target_prediction_mean_square": (
                off_target_prediction_power
            ),
            "target_frequency_recovery": rows,
        }

        # Panel 1: time domain.
        axes[i, 0].plot(
            t, target,
            label="Target",
            linewidth=1.2,
        )

        axes[i, 0].plot(
            t, prediction,
            label="Prediction",
            linewidth=1.0,
            alpha=0.85,
        )

        axes[i, 0].set_title(f"{name}: time domain")
        axes[i, 0].set_xlabel("Time (s)")
        axes[i, 0].set_ylabel("Amplitude")
        axes[i, 0].legend()
        axes[i, 0].grid(alpha=0.2)

        # Panel 2: spectrum overlay.
        visible = frequencies <= 60

        axes[i, 1].plot(
            frequencies[visible],
            target_amp[visible],
            "o-",
            markersize=2,
            label="Target",
        )

        axes[i, 1].plot(
            frequencies[visible],
            pred_amp[visible],
            "x-",
            markersize=3,
            label="Prediction",
        )

        axes[i, 1].set_title(f"{name}: spectrum")
        axes[i, 1].set_xlabel("Frequency (Hz)")
        axes[i, 1].set_ylabel("Amplitude")
        axes[i, 1].set_ylim(0, 1.1)
        axes[i, 1].legend()
        axes[i, 1].grid(alpha=0.2)

        # Panel 3: residual spectrum over all positive
        # frequencies. The floor is for display only.
        residual_amp = np.abs(
            np.fft.rfft(residual)
        ) / n

        if n % 2 == 0:
            residual_amp[1:-1] *= 2
        else:
            residual_amp[1:] *= 2

        axes[i, 2].semilogy(
            frequencies,
            np.maximum(residual_amp, 1e-16),
        )

        axes[i, 2].set_title(
            f"{name}: residual spectrum"
        )
        axes[i, 2].set_xlabel("Frequency (Hz)")
        axes[i, 2].set_ylabel("Residual amplitude")
        axes[i, 2].set_ylim(1e-12, 2)
        axes[i, 2].grid(alpha=0.2)

        for frequency in TARGET_FREQUENCIES:
            axes[i, 2].axvline(
                frequency,
                linestyle="--",
                alpha=0.4,
                color="gray",
            )

    fig.tight_layout()

    fig.savefig(
        OUT / "pilot_spectrum_comparison.png",
        dpi=200,
    )

    plt.close(fig)

    with (OUT / "frequency_recovery.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=list(all_rows[0]),
        )

        writer.writeheader()
        writer.writerows(all_rows)

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"\nOutput: {OUT}")
    print("E6.3 EQUAL-ENERGY SPECTRUM ANALYSIS: PASSED")


if __name__ == "__main__":
    main()
