
"""E2: construct and verify candidate 1D fitting signals."""

import json
from datetime import datetime, timezone
from uuid import uuid4
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from datasets import make_1d_coordinates
from experiments.E_frequency_analysis.verify_frequency_mixing import (
    amplitude_spectrum,
)


N = 1024
FS = 1024.0
TOL = 1e-10

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = (
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    + "_E2_signals_"
    + uuid4().hex[:8]
)
OUT = ROOT / "results" / "smoke" / RUN_ID

SIGNAL_SPECS = {
    "low": [(3.0, 1.0)],
    "mix": [(3.0, 1.0), (15.0, 0.5), (40.0, 0.3)],
}


def construct_signal(t, components):
    signal = np.zeros_like(t)

    for frequency, amplitude in components:
        signal += amplitude * np.sin(
            2 * np.pi * frequency * t
        )

    return signal


def main():
    OUT.mkdir(parents=True, exist_ok=False)

    coords, time_s = make_1d_coordinates(
        n=N,
        sample_rate_hz=FS,
        t0_s=0.0,
        device="cpu",
    )

    coords = coords.cpu().numpy()
    t = time_s.cpu().numpy().reshape(-1)

    assert coords.shape == (N, 1)
    assert len(t) == N

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))

    summary = {
        "experiment": "E2_signal_construction",
        "configuration_status": "candidate",
        "n_samples": N,
        "sample_rate_hz": FS,
        "signals": {},
    }

    passed = True

    for i, (name, components) in enumerate(
        SIGNAL_SPECS.items()
    ):
        target = construct_signal(t, components)

        frequencies, amplitudes = amplitude_spectrum(
            target, FS
        )

        mask = np.zeros(len(frequencies), dtype=bool)

        expected_energy = sum(
            amp**2 / 2 for _, amp in components
        )

        actual_energy = float(np.mean(target**2))

        # Parseval consistency.
        spectrum = np.fft.fft(target, norm="ortho")
        frequency_energy = float(
            np.mean(np.abs(spectrum)**2)
        )

        component_results = []

        for f, a in components:
            idx = int(np.argmin(np.abs(frequencies - f)))
            mask[idx] = True

            measured_frequency = float(frequencies[idx])
            measured_amplitude = float(amplitudes[idx])

            freq_error = abs(measured_frequency - f)
            amp_error = abs(measured_amplitude - a)

            passed = passed and (
                freq_error < TOL and amp_error < TOL
            )

            component_results.append({
                "frequency_hz": f,
                "expected_amplitude": a,
                "measured_frequency_hz": measured_frequency,
                "measured_amplitude": measured_amplitude,
                "amplitude_error": amp_error,
                "theoretical_energy_share": (
                    (a**2 / 2) / expected_energy
                ),
            })

        off_target = float(np.max(amplitudes[~mask]))
        energy_error = abs(actual_energy - expected_energy)
        parseval_error = abs(actual_energy - frequency_energy)

        passed = passed and (
            off_target < TOL
            and energy_error < TOL
            and parseval_error < TOL
        )

        # Save original physical amplitudes.
        np.savez_compressed(
            OUT / f"{name}.npz",
            coords=coords,
            time_s=t.reshape(-1, 1),
            target=target.reshape(-1, 1),
        )

        summary["signals"][name] = {
            "components": component_results,
            "target_shape": [N, 1],
            "mean": float(np.mean(target)),
            "min": float(np.min(target)),
            "max": float(np.max(target)),
            "time_mean_square": actual_energy,
            "expected_mean_square": expected_energy,
            "frequency_mean_square": frequency_energy,
            "parseval_error": parseval_error,
            "max_off_target_amplitude": off_target,
        }

        axes[i, 0].plot(t, target)
        axes[i, 0].set_title(f"{name}: time domain")
        axes[i, 0].set_xlabel("Time (s)")
        axes[i, 0].set_ylabel("Amplitude")
        axes[i, 0].grid(alpha=0.25)

        shown = frequencies <= 50

        axes[i, 1].stem(
            frequencies[shown],
            amplitudes[shown],
        )

        axes[i, 1].set_title(f"{name}: amplitude spectrum")
        axes[i, 1].set_xlabel("Frequency (Hz)")
        axes[i, 1].set_ylabel("Amplitude")
        axes[i, 1].set_ylim(0, 1.15)
        axes[i, 1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT / "signals.png", dpi=200)
    plt.close(fig)

    summary["status"] = "PASSED" if passed else "FAILED"

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"\nOutput directory: {OUT}")

    if not passed:
        raise RuntimeError("E2 verification failed")


if __name__ == "__main__":
    main()
