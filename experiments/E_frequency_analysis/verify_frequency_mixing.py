
"""E1: deterministic verification of sum and difference frequencies."""

import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from datasets import make_1d_coordinates


N = 1024
FS = 1024.0
F1 = 3.0
F2 = 5.0
T0 = 0.0
TOL = 1e-10

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = (
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    + "_E1_frequency_mixing_"
    + uuid4().hex[:8]
)

OUT = ROOT / "results" / "smoke" / RUN_ID


def amplitude_spectrum(signal, sample_rate):
    """Return one-sided amplitude spectrum, including DC."""

    n = len(signal)
    frequencies = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    amplitude = np.abs(np.fft.rfft(signal)) / n

    if n % 2 == 0:
        amplitude[1:-1] *= 2.0
    else:
        amplitude[1:] *= 2.0

    return frequencies, amplitude


def main():
    OUT.mkdir(parents=True, exist_ok=False)

    # 1. Reuse the shared dataset interface.
    coords, time_s = make_1d_coordinates(
        n=N,
        sample_rate_hz=FS,
        t0_s=T0,
        device="cpu",
    )

    t = time_s.detach().cpu().numpy().reshape(-1)

    # 2. Verify physical sampling interval.
    assert len(t) == N
    assert np.allclose(
        np.diff(t), 1.0 / FS, atol=TOL, rtol=0
    )

    # 3. Construct two known-frequency signals.
    x1 = np.cos(2 * np.pi * F1 * t)
    x2 = np.cos(2 * np.pi * F2 * t)

    # 4. Hadamard product and theoretical reference.
    y = x1 * x2

    y_theory = (
        0.5 * np.cos(2 * np.pi * (F1 - F2) * t)
        + 0.5 * np.cos(2 * np.pi * (F1 + F2) * t)
    )

    identity_error = float(np.max(np.abs(y - y_theory)))

    signals = {
        "x1": (x1, {3.0: 1.0}),
        "x2": (x2, {5.0: 1.0}),
        "product": (y, {2.0: 0.5, 8.0: 0.5}),
    }

    rows = []
    summary = {
        "experiment": "E1_frequency_mixing",
        "identity_max_abs_error": identity_error,
        "signals": {},
    }

    passed = identity_error < TOL

    # 5. FFT verification and visualization.
    fig, axes = plt.subplots(3, 2, figsize=(11, 9))

    for i, (name, (signal, expected)) in enumerate(
        signals.items()
    ):
        frequencies, amplitude = amplitude_spectrum(
            signal, FS
        )

        expected_mask = np.zeros(
            len(frequencies), dtype=bool
        )

        peak_results = []

        for expected_freq, expected_amp in expected.items():

            index = int(
                np.argmin(np.abs(frequencies - expected_freq))
            )

            measured_freq = float(frequencies[index])
            measured_amp = float(amplitude[index])

            frequency_error = abs(
                measured_freq - expected_freq
            )
            amplitude_error = abs(
                measured_amp - expected_amp
            )

            expected_mask[index] = True

            peak_pass = (
                frequency_error < TOL
                and amplitude_error < TOL
            )

            passed = passed and peak_pass

            result = {
                "signal": name,
                "expected_freq_hz": expected_freq,
                "measured_freq_hz": measured_freq,
                "expected_amplitude": expected_amp,
                "measured_amplitude": measured_amp,
                "amplitude_error": amplitude_error,
                "passed": bool(peak_pass),
            }

            rows.append(result)
            peak_results.append(result)

        leakage = float(
            np.max(amplitude[~expected_mask])
        )

        passed = passed and leakage < TOL

        summary["signals"][name] = {
            "expected_peaks": peak_results,
            "max_off_target_amplitude": leakage,
        }

        # Time-domain signal.
        axes[i, 0].plot(t, signal, linewidth=1.2)
        axes[i, 0].set_title(f"{name}: time domain")
        axes[i, 0].set_xlabel("Time (s)")
        axes[i, 0].set_ylabel("Amplitude")
        axes[i, 0].grid(alpha=0.25)

        # Frequency-domain signal.
        shown = frequencies <= 20

        axes[i, 1].stem(
            frequencies[shown],
            amplitude[shown],
        )

        axes[i, 1].set_title(f"{name}: amplitude spectrum")
        axes[i, 1].set_xlabel("Frequency (Hz)")
        axes[i, 1].set_ylabel("Amplitude")
        axes[i, 1].set_xlim(0, 20)
        axes[i, 1].set_ylim(0, 1.15)
        axes[i, 1].grid(alpha=0.25)

        for f, a in expected.items():
            axes[i, 1].annotate(
                f"{f:g} Hz",
                (f, a),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
            )

    fig.tight_layout()
    fig.savefig(OUT / "spectrum.png", dpi=200)
    plt.close(fig)

    # 6. Save configuration and numerical results.
    config = {
        "kind": "smoke",
        "n_samples": N,
        "sample_rate_hz": FS,
        "t0_s": T0,
        "input_frequencies_hz": [F1, F2],
        "input_amplitudes": [1.0, 1.0],
        "dtype": str(t.dtype),
        "device": "cpu",
        "fft": "rfft",
        "spectrum": "one-sided amplitude",
        "tolerance": TOL,
    }

    # JSON syntax is also valid YAML.
    (OUT / "config.yaml").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    with (OUT / "metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    summary["status"] = "PASSED" if passed else "FAILED"

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "matplotlib": matplotlib.__version__,
    }

    (OUT / "environment.json").write_text(
        json.dumps(environment, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"\nOutput directory: {OUT}")

    if not passed:
        raise RuntimeError("Frequency mixing verification failed")


if __name__ == "__main__":
    main()
