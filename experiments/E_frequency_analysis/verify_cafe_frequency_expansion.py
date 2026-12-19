
"""E8.2: controlled frequency expansion of real CAFE branches."""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "results" / "smoke" / (
    "20261219T074545Z_E8_1_intermediate_spectra_9196914a"
)

OUT = ROOT / "results" / "smoke" / (
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    + "_E8_2_controlled_frequency_expansion_"
    + uuid4().hex[:8]
)

FS = 1024.0
CUTOFF = 140.0


def lowpass(feature, cutoff):

    n = feature.shape[0]

    frequencies = np.fft.fftfreq(
        n,
        d=1.0 / FS,
    )

    spectrum = np.fft.fft(feature, axis=0)

    spectrum[
        np.abs(frequencies) > cutoff, :
    ] = 0

    return np.fft.ifft(
        spectrum,
        axis=0,
    ).real


def calculate_power(feature):

    n = feature.shape[0]

    frequencies = np.fft.rfftfreq(
        n,
        d=1.0 / FS,
    )

    spectrum = np.fft.rfft(
        feature,
        axis=0,
        norm="ortho",
    )

    power = np.mean(
        np.abs(spectrum) ** 2,
        axis=1,
    )

    if n % 2 == 0:
        power[1:-1] *= 2
    else:
        power[1:] *= 2

    return frequencies, power


def analyze(feature, support_limit):

    frequencies, raw_power = calculate_power(feature)

    total = float(raw_power.sum())

    assert total > 0

    normalized = raw_power / total

    return {
        "channels": int(feature.shape[1]),
        "mean_square": float(np.mean(feature ** 2)),
        "energy_above_140_hz": float(
            normalized[frequencies > CUTOFF].sum()
        ),
        "energy_above_280_hz": float(
            normalized[frequencies > 2 * CUTOFF].sum()
        ),
        "energy_above_420_hz": float(
            normalized[frequencies > 3 * CUTOFF].sum()
        ),
        "theoretical_support_limit_hz": support_limit,
        "outside_support_energy_share": float(
            normalized[
                frequencies > support_limit
            ].sum()
        ),
    }


def main():

    assert 3 * CUTOFF < FS / 2

    OUT.mkdir(parents=True, exist_ok=False)

    data = np.load(
        SOURCE / "intermediate_features.npz"
    )

    summary = {
        "experiment": "E8_2_controlled_frequency_expansion",
        "source": SOURCE.name,
        "sample_rate_hz": FS,
        "cutoff_hz": CUTOFF,
        "states": {},
    }

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 8),
    )

    for i, state in enumerate(
        ("initial", "trained")
    ):

        branches = [
            data[f"{state}_branch_{j}"].astype(
                np.float64
            )
            for j in range(3)
        ]

        # First verify the original product.
        original_product = (
            branches[0]
            * branches[1]
            * branches[2]
        )

        np.testing.assert_allclose(
            original_product,
            data[f"{state}_mult_block"],
            rtol=1e-6,
            atol=1e-10,
        )

        # Controlled band-limited real features.
        filtered = [
            lowpass(branch, CUTOFF)
            for branch in branches
        ]

        pair_product = filtered[0] * filtered[1]

        triple_product = (
            pair_product * filtered[2]
        )

        results = {
            "original_product": analyze(
                original_product, FS / 2
            ),
            "filtered_branches": [
                analyze(branch, CUTOFF)
                for branch in filtered
            ],
            "pair_product": analyze(
                pair_product, 2 * CUTOFF
            ),
            "triple_product": analyze(
                triple_product, 3 * CUTOFF
            ),
        }

        for row in results["filtered_branches"]:

            assert (
                row["outside_support_energy_share"]
                < 1e-20
            )

        assert (
            results["pair_product"]
            ["outside_support_energy_share"]
            < 1e-20
        )

        assert (
            results["triple_product"]
            ["outside_support_energy_share"]
            < 1e-20
        )

        summary["states"][state] = results

        # Panel 1: filtered input branches.
        for j, branch in enumerate(filtered):

            frequency, power = calculate_power(branch)

            axes[i, 0].semilogy(
                frequency,
                np.maximum(
                    power / power.sum(),
                    1e-18,
                ),
                label=f"Branch {j + 1}",
                linewidth=1.0,
            )

        # Panel 2 and 3: product spectra.
        for j, feature, title, limit in (
            (1, pair_product, "Two branches", 280),
            (2, triple_product, "Three branches", 420),
        ):

            frequency, power = calculate_power(feature)

            axes[i, j].semilogy(
                frequency,
                np.maximum(
                    power / power.sum(),
                    1e-18,
                ),
                label=title,
                linewidth=1.0,
            )

            axes[i, j].axvline(
                limit,
                color="red",
                linestyle="--",
                label=f"{limit} Hz support",
            )

        axes[i, 0].set_title(
            f"{state}: filtered branches"
        )

        axes[i, 1].set_title(
            f"{state}: two-branch product"
        )

        axes[i, 2].set_title(
            f"{state}: three-branch product"
        )

        for ax in axes[i]:

            ax.axvline(
                CUTOFF,
                linestyle="--",
                color="gray",
                alpha=0.7,
            )

            ax.set_xlim(0, FS / 2)
            ax.set_ylim(1e-16, 1.0)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("Normalized spectral energy")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)

        print(f"\n[{state.upper()}]")

        for key in (
            "pair_product",
            "triple_product",
        ):
            print(
                key,
                json.dumps(
                    results[key],
                    indent=2,
                ),
            )

    fig.tight_layout()

    fig.savefig(
        OUT / "controlled_frequency_expansion.png",
        dpi=200,
    )

    plt.close(fig)

    summary["status"] = "PASSED"

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nOutput:", OUT)
    print("E8.2 CONTROLLED FREQUENCY EXPANSION: PASSED")


if __name__ == "__main__":
    main()
