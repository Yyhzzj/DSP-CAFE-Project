"""Numerical regression tests for formal 1D signals."""

import math
import unittest

import torch

from metrics.frequency_metrics import compute_frequency_metrics
from signal_data import (
    SIGNAL_SPECS,
    make_1d_signal,
)


# Independent expected values.
# Do not derive these from the production signal definitions.
N = 1024
FS = 1024.0
ATOL = 1e-7

LOW_ID = "signal_low_3hz_v1"
MIX_ID = "signal_mix_3_15_40hz_v1"

EXPECTED = {
    LOW_ID: {
        "components": (
            (3, 1.0, 0.0),
        ),
        "band_energy": (0.5, 0.0, 0.0),
        "mean_square": 0.5,
    },
    MIX_ID: {
        "components": (
            (3, 1.0, 0.0),
            (15, 0.5, 0.0),
            (40, 0.3, 0.0),
        ),
        "band_energy": (0.5, 0.125, 0.045),
        "mean_square": 0.67,
    },
}


def generate(data_id, device="cpu"):
    return make_1d_signal(
        data_id=data_id,
        n=N,
        sample_rate_hz=FS,
        device=device,
    )


def single_sided_spectrum(target):
    """Return normalized complex coefficients and amplitudes."""

    spectrum = torch.fft.rfft(
        target.squeeze(1).double()
    ) / N

    amplitude = spectrum.abs()

    # DC and Nyquist are not doubled.
    amplitude[1:-1] *= 2.0

    return spectrum, amplitude


class FormalSignalTests(unittest.TestCase):

    def test_01_layout_and_coordinates(self):

        self.assertEqual(
            set(SIGNAL_SPECS),
            set(EXPECTED),
        )

        expected_coords = (
            2.0 * torch.arange(N, dtype=torch.float64)
            / (N - 1) - 1.0
        ).unsqueeze(1).float()

        for data_id in EXPECTED:
            with self.subTest(data_id=data_id):

                coords, target = generate(data_id)

                self.assertEqual(coords.shape, (N, 1))
                self.assertEqual(target.shape, (N, 1))

                self.assertEqual(coords.dtype, torch.float32)
                self.assertEqual(target.dtype, torch.float32)

                self.assertEqual(coords.device, target.device)

                self.assertTrue(torch.isfinite(coords).all())
                self.assertTrue(torch.isfinite(target).all())

                torch.testing.assert_close(
                    coords,
                    expected_coords,
                    atol=ATOL,
                    rtol=0.0,
                )

    def test_02_physical_signal_samples(self):

        # Independent scalar implementation using Python math.
        for data_id, spec in EXPECTED.items():
            with self.subTest(data_id=data_id):

                _, target = generate(data_id)

                expected = torch.tensor([
                    sum(
                        a * math.sin(
                            2 * math.pi * f * (n / FS)
                            + phase
                        )
                        for f, a, phase in spec["components"]
                    )
                    for n in range(N)
                ], dtype=torch.float32).unsqueeze(1)

                torch.testing.assert_close(
                    target,
                    expected,
                    atol=2e-7,
                    rtol=0.0,
                )

                self.assertAlmostEqual(
                    target[0, 0].item(), 0.0, places=7
                )

    def test_03_frequency_and_amplitude(self):

        freqs = torch.fft.rfftfreq(
            N, d=1.0 / FS, dtype=torch.float64
        )

        for data_id, spec in EXPECTED.items():
            with self.subTest(data_id=data_id):

                _, target = generate(data_id)
                _, amplitudes = single_sided_spectrum(target)

                expected_bins = [
                    f for f, _, _ in spec["components"]
                ]

                detected_bins = sorted(
                    torch.topk(
                        amplitudes,
                        k=len(expected_bins),
                    ).indices.tolist()
                )

                self.assertEqual(
                    detected_bins,
                    expected_bins,
                )

                for f, amplitude, _ in spec["components"]:

                    self.assertEqual(freqs[f].item(), f)

                    self.assertAlmostEqual(
                        amplitudes[f].item(),
                        amplitude,
                        delta=ATOL,
                    )

    def test_04_phase_recovery(self):

        for data_id, spec in EXPECTED.items():
            with self.subTest(data_id=data_id):

                _, target = generate(data_id)
                spectrum, _ = single_sided_spectrum(target)

                for f, _, expected_phase in spec["components"]:

                    # Correct the phase of a sine coefficient.
                    measured_phase = torch.angle(
                        1j * spectrum[f]
                    ).item()

                    wrapped_error = math.atan2(
                        math.sin(measured_phase - expected_phase),
                        math.cos(measured_phase - expected_phase),
                    )

                    self.assertLess(
                        abs(wrapped_error),
                        1e-6,
                    )

    def test_05_off_target_spectrum(self):

        for data_id, spec in EXPECTED.items():
            with self.subTest(data_id=data_id):

                _, target = generate(data_id)
                _, amplitudes = single_sided_spectrum(target)

                mask = torch.ones_like(
                    amplitudes, dtype=torch.bool
                )

                for f, _, _ in spec["components"]:
                    mask[f] = False

                self.assertLess(
                    amplitudes[mask].max().item(),
                    ATOL,
                )

    def test_06_energy_and_parseval(self):

        for data_id, spec in EXPECTED.items():
            with self.subTest(data_id=data_id):

                _, target = generate(data_id)
                x = target.squeeze(1).double()

                time_energy = x.square().mean().item()

                spectrum = torch.fft.fft(
                    x, norm="ortho"
                )

                frequency_energy = (
                    spectrum.abs().square().mean().item()
                )

                self.assertAlmostEqual(
                    time_energy,
                    spec["mean_square"],
                    delta=ATOL,
                )

                self.assertAlmostEqual(
                    frequency_energy,
                    time_energy,
                    delta=1e-12,
                )

    def test_07_public_frequency_metrics(self):

        for data_id, spec in EXPECTED.items():
            with self.subTest(data_id=data_id):

                _, target = generate(data_id)

                # With prediction=0, residual energy equals
                # the energy of the target signal.
                metrics = compute_frequency_metrics(
                    torch.zeros_like(target),
                    target,
                    task_type="signal",
                    sample_rate_hz=FS,
                    boundaries=(10.0, 25.0),
                )

                for band, expected_energy in zip(
                    ("low", "mid", "high"),
                    spec["band_energy"],
                ):
                    self.assertAlmostEqual(
                        metrics[f"{band}_mse_contribution"],
                        expected_energy,
                        delta=ATOL,
                    )

                self.assertAlmostEqual(
                    metrics["frequency_mse"],
                    spec["mean_square"],
                    delta=ATOL,
                )

                self.assertEqual(metrics["low_bin_count"], 19)
                self.assertEqual(metrics["mid_bin_count"], 30)
                self.assertEqual(metrics["high_bin_count"], 975)

                self.assertLess(
                    metrics["parseval_error"],
                    1e-12,
                )

    def test_08_invalid_arguments(self):

        invalid_parameters = [
            ("unknown_signal", N, FS),
            ("sine_1hz", N, FS),
            (None, N, FS),
            (LOW_ID, 512, FS),
            (LOW_ID, N, 512.0),
            (LOW_ID, N, float("nan")),
            (LOW_ID, N, float("inf")),
            (LOW_ID, N, -1.0),
            (LOW_ID, True, FS),
            (LOW_ID, 1024.0, FS),
            (LOW_ID, N, True),
            (LOW_ID, N, "1024"),
        ]

        for data_id, n, fs in invalid_parameters:
            with self.subTest(data_id=data_id, n=n, fs=fs):

                with self.assertRaises(ValueError):
                    make_1d_signal(
                        data_id=data_id,
                        n=n,
                        sample_rate_hz=fs,
                    )

    def test_09_seed_independence(self):

        with torch.random.fork_rng(devices=[]):

            for data_id in EXPECTED:

                torch.random.default_generator.manual_seed(42)
                coords_a, target_a = generate(data_id)

                torch.random.default_generator.manual_seed(43)
                coords_b, target_b = generate(data_id)

                self.assertTrue(torch.equal(coords_a, coords_b))
                self.assertTrue(torch.equal(target_a, target_b))

    @unittest.skipUnless(
        torch.cuda.is_available(),
        "CUDA unavailable",
    )
    def test_10_cpu_cuda_consistency(self):

        for data_id in EXPECTED:
            with self.subTest(data_id=data_id):

                coords_cpu, target_cpu = generate(data_id)
                coords_gpu, target_gpu = generate(data_id, "cuda")

                self.assertTrue(coords_gpu.is_cuda)
                self.assertTrue(target_gpu.is_cuda)

                torch.testing.assert_close(
                    coords_cpu,
                    coords_gpu.cpu(),
                    atol=2e-7,
                    rtol=0.0,
                )

                torch.testing.assert_close(
                    target_cpu,
                    target_gpu.cpu(),
                    atol=2e-7,
                    rtol=0.0,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)