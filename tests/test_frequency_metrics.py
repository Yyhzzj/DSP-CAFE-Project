
"""Unit tests for E4 frequency-domain evaluation."""

import math
import unittest

import torch

from metrics.frequency_metrics import (
    make_1d_frequency_masks,
    make_2d_frequency_masks,
    compute_frequency_metrics,
)


SIGNAL_BANDS = (10.0, 25.0)
IMAGE_BANDS = (1.0 / 3.0, 2.0 / 3.0)
BANDS = ("low", "mid", "high")


class FrequencyMetricsTests(unittest.TestCase):

    def setUp(self):
        self.n = 1024
        self.fs = 1024.0

        self.t = (
            torch.arange(self.n, dtype=torch.float64)
            / self.fs
        ).reshape(-1, 1)

        self.components = {
            "low": torch.sin(
                2 * math.pi * 3 * self.t
            ),
            "mid": 0.5 * torch.sin(
                2 * math.pi * 15 * self.t
            ),
            "high": 0.3 * torch.sin(
                2 * math.pi * 40 * self.t
            ),
        }

        self.target = sum(self.components.values())

    def signal_metrics(self, prediction, target, fs=None):
        return compute_frequency_metrics(
            prediction,
            target,
            task_type="signal",
            sample_rate_hz=self.fs if fs is None else fs,
            boundaries=SIGNAL_BANDS,
        )

    def image_metrics(
        self, prediction, target, shape, normalize=False
    ):
        return compute_frequency_metrics(
            prediction,
            target,
            task_type="image",
            grid_shape=shape,
            normalize=normalize,
            boundaries=IMAGE_BANDS,
        )

    def assert_energy_conservation(self, metrics):

        contributions = sum(
            metrics[f"{band}_mse_contribution"]
            for band in BANDS
        )

        self.assertAlmostEqual(
            contributions,
            metrics["frequency_mse"],
            places=10,
        )

        self.assertAlmostEqual(
            metrics["frequency_mse"],
            metrics["frequency_time_mse"],
            places=10,
        )

        self.assertLess(
            metrics["parseval_error"],
            1e-10,
        )

    def check_missing_band(self, band, expected_mse):

        prediction = (
            self.target - self.components[band]
        )

        metrics = self.signal_metrics(
            prediction,
            self.target,
        )

        self.assertAlmostEqual(
            metrics["frequency_mse"],
            expected_mse,
            places=10,
        )

        self.assertAlmostEqual(
            metrics[f"{band}_error_share"],
            1.0,
            places=10,
        )

        self.assertAlmostEqual(
            metrics[f"{band}_relative_energy_error"],
            1.0,
            places=10,
        )

        self.assertAlmostEqual(
            metrics[f"{band}_mse_contribution"],
            expected_mse,
            places=10,
        )

        for other in BANDS:
            if other != band:
                self.assertLess(
                    metrics[f"{other}_mse_contribution"],
                    1e-10,
                )

        self.assert_energy_conservation(metrics)

    # T01
    def test_01_missing_low_frequency(self):
        self.check_missing_band("low", 0.5)

    # T02
    def test_02_missing_mid_frequency(self):
        self.check_missing_band("mid", 0.125)

    # T03
    def test_03_missing_high_frequency(self):
        self.check_missing_band("high", 0.045)

    # T04
    def test_04_exact_match_and_zero_target(self):

        metrics = self.signal_metrics(
            self.target.clone(),
            self.target,
        )

        self.assertEqual(metrics["frequency_mse"], 0.0)

        for band in BANDS:
            self.assertEqual(
                metrics[f"{band}_freq_error"], 0.0
            )
            self.assertEqual(
                metrics[f"{band}_mse_contribution"], 0.0
            )
            self.assertIsNone(
                metrics[f"{band}_error_share"]
            )

        zeros = torch.zeros_like(self.target)

        metrics = self.signal_metrics(zeros, zeros)

        for band in BANDS:
            self.assertIsNone(
                metrics[f"{band}_relative_energy_error"]
            )

        metrics = self.signal_metrics(
            self.components["low"],
            zeros,
        )

        self.assertAlmostEqual(
            metrics["frequency_mse"], 0.5, places=10
        )

        for band in BANDS:
            self.assertIsNone(
                metrics[f"{band}_relative_energy_error"]
            )

    # T05
    def test_05_phase_error(self):

        target = torch.sin(
            2 * math.pi * 3 * self.t
        )

        prediction = torch.cos(
            2 * math.pi * 3 * self.t
        )

        metrics = self.signal_metrics(
            prediction,
            target,
        )

        self.assertAlmostEqual(
            metrics["frequency_mse"],
            1.0,
            places=10,
        )

        self.assertAlmostEqual(
            metrics["low_relative_energy_error"],
            2.0,
            places=10,
        )

        self.assertAlmostEqual(
            metrics["low_error_share"],
            1.0,
            places=10,
        )

        self.assert_energy_conservation(metrics)

    # T06
    def test_06_physical_sample_rate(self):

        n = 64

        indices = torch.arange(
            n,
            dtype=torch.float64,
        ).reshape(-1, 1)

        signal = torch.sin(
            2 * math.pi * 8 * indices / n
        )

        zeros = torch.zeros_like(signal)

        # The same discrete sequence corresponds to
        # 8 Hz at fs=64 and 16 Hz at fs=128.
        result_a = self.signal_metrics(
            zeros, signal, fs=64.0
        )

        result_b = self.signal_metrics(
            zeros, signal, fs=128.0
        )

        self.assertAlmostEqual(
            result_a["low_error_share"],
            1.0,
            places=10,
        )

        self.assertAlmostEqual(
            result_b["mid_error_share"],
            1.0,
            places=10,
        )

    # T07
        # T07
    def test_07_odd_even_masks(self):

        for n in (63, 64, 127, 128, 1023, 1024):

            with self.subTest(n=n):

                frequencies, masks = (
                    make_1d_frequency_masks(
                        n,
                        1024.0,
                        boundaries_hz=SIGNAL_BANDS,
                    )
                )

                self.assertEqual(
                    frequencies.shape,
                    (n,),
                )

                coverage = sum(
                    masks[b].int()
                    for b in BANDS
                )

                self.assertTrue(
                    bool((coverage == 1).all())
                )

                # Independent integer reference:
                # |f_k| = |k| * fs / n
                indices = torch.arange(n)

                abs_bins = torch.minimum(
                    indices,
                    n - indices,
                )

                scaled = abs_bins * 1024

                expected = {
                    "low": scaled < 10 * n,
                    "mid": (
                        (scaled >= 10 * n)
                        & (scaled < 25 * n)
                    ),
                    "high": scaled >= 25 * n,
                }

                for band in BANDS:
                    self.assertTrue(
                        torch.equal(
                            masks[band],
                            expected[band],
                        )
                    )

    # T08
    def test_08_empty_bands(self):

        target = torch.tensor(
            [[1.0]],
            dtype=torch.float64,
        )

        prediction = torch.zeros_like(target)

        metrics = self.signal_metrics(
            prediction,
            target,
        )

        self.assertEqual(
            metrics["low_bin_count"], 1
        )

        self.assertEqual(
            metrics["mid_bin_count"], 0
        )

        self.assertEqual(
            metrics["high_bin_count"], 0
        )

        self.assertIsNone(metrics["mid_freq_error"])
        self.assertIsNone(metrics["high_freq_error"])

        self.assertEqual(
            metrics["mid_mse_contribution"], 0.0
        )

        self.assertEqual(
            metrics["high_mse_contribution"], 0.0
        )

        self.assert_energy_conservation(metrics)

    # T09
    def test_09_rgb_checkerboard(self):

        h, w = 8, 12

        yy, xx = torch.meshgrid(
            torch.arange(h),
            torch.arange(w),
            indexing="ij",
        )

        checker = (
            1.0 - 2.0 * ((xx + yy) % 2)
        ).to(torch.float64)

        target = torch.full(
            (h, w, 3),
            0.5,
            dtype=torch.float64,
        )

        # Add high-frequency texture only to red.
        target[:, :, 0] += 0.1 * checker

        prediction = torch.full_like(target, 0.5)

        metrics = self.image_metrics(
            prediction.reshape(-1, 3),
            target.reshape(-1, 3),
            (h, w),
        )

        # RGB aggregation divides the red-channel
        # error by the three total channels.
        expected_mse = 0.1**2 / 3

        self.assertAlmostEqual(
            metrics["frequency_mse"],
            expected_mse,
            places=10,
        )

        self.assertAlmostEqual(
            metrics["high_error_share"],
            1.0,
            places=10,
        )

        self.assertAlmostEqual(
            metrics["high_relative_energy_error"],
            1.0,
            places=10,
        )

        self.assert_energy_conservation(metrics)

    # T10
    def test_10_image_normalization(self):

        generator = torch.Generator().manual_seed(42)

        target = torch.rand(
            (8 * 12, 3),
            generator=generator,
            dtype=torch.float32,
        )

        prediction = target + 0.1

        result_unit = self.image_metrics(
            prediction,
            target,
            (8, 12),
            normalize=False,
        )

        result_normalized = self.image_metrics(
            2 * prediction - 1,
            2 * target - 1,
            (8, 12),
            normalize=True,
        )

        for key in (
            "frequency_mse",
            "low_mse_contribution",
            "mid_mse_contribution",
            "high_mse_contribution",
        ):
            self.assertAlmostEqual(
                result_unit[key],
                result_normalized[key],
                places=7,
            )

        self.assert_energy_conservation(result_unit)
        self.assert_energy_conservation(result_normalized)

    # T11
    def test_11_rectangular_odd_grid(self):

        generator = torch.Generator().manual_seed(42)

        for h, w in ((7, 9), (8, 12), (9, 8)):

            with self.subTest(shape=(h, w)):

                radius, masks = make_2d_frequency_masks(
                    (h, w),
                    boundaries=IMAGE_BANDS,
                )

                self.assertEqual(radius.shape, (h, w))

                coverage = sum(
                    masks[b].int()
                    for b in BANDS
                )

                self.assertTrue(
                    bool((coverage == 1).all())
                )

                target = torch.rand(
                    (h * w, 3),
                    generator=generator,
                    dtype=torch.float64,
                )

                noise = 0.1 * torch.randn(
                    (h * w, 3),
                    generator=generator,
                    dtype=torch.float64,
                )

                prediction = target + noise

                metrics = self.image_metrics(
                    prediction,
                    target,
                    (h, w),
                )

                self.assert_energy_conservation(metrics)

                self.assertEqual(
                    sum(
                        metrics[f"{b}_bin_count"]
                        for b in BANDS
                    ),
                    h * w,
                )

                self.assertAlmostEqual(
                    sum(
                        metrics[f"{b}_error_share"]
                        for b in BANDS
                    ),
                    1.0,
                    places=10,
                )

    # T12
    def test_12_invalid_input(self):

        with self.assertRaises(ValueError):
            self.signal_metrics(
                self.target[:-1],
                self.target,
            )

        with self.assertRaises(ValueError):
            make_1d_frequency_masks(
                0,
                1024,
                boundaries_hz=SIGNAL_BANDS,
            )

        with self.assertRaises(ValueError):
            make_1d_frequency_masks(
                1024,
                -1,
                boundaries_hz=SIGNAL_BANDS,
            )

        with self.assertRaises(ValueError):
            make_1d_frequency_masks(
                1024,
                1024,
                boundaries_hz=(25.0, 10.0),
            )

        with self.assertRaises(ValueError):
            make_2d_frequency_masks(
                (0, 8),
                boundaries=IMAGE_BANDS,
            )

        with self.assertRaises(ValueError):
            self.image_metrics(
                torch.zeros(10, 3),
                torch.zeros(10, 3),
                (8, 8),
            )

        invalid = self.target.clone()
        invalid[0] = float("nan")

        with self.assertRaises(FloatingPointError):
            self.signal_metrics(
                invalid,
                self.target,
            )

    # T13
    @unittest.skipUnless(
        torch.cuda.is_available(),
        "CUDA unavailable",
    )
    def test_13_cpu_cuda_consistency(self):

        prediction = (
            self.target - self.components["high"]
        )

        cpu = self.signal_metrics(
            prediction,
            self.target,
        )

        gpu = self.signal_metrics(
            prediction.cuda(),
            self.target.cuda(),
        )

        for key, value in cpu.items():
            if value is None:
                self.assertIsNone(gpu[key])
            else:
                self.assertAlmostEqual(
                    value,
                    gpu[key],
                    places=9,
                )

        generator = torch.Generator().manual_seed(42)

        target = torch.rand(
            (7 * 12, 3),
            generator=generator,
            dtype=torch.float64,
        )

        prediction = target + 0.05

        cpu = self.image_metrics(
            prediction,
            target,
            (7, 12),
        )

        gpu = self.image_metrics(
            prediction.cuda(),
            target.cuda(),
            (7, 12),
        )

        for key, value in cpu.items():
            if value is None:
                self.assertIsNone(gpu[key])
            else:
                self.assertAlmostEqual(
                    value,
                    gpu[key],
                    places=9,
                )

        # T14
    def test_14_signal_boundary_roundoff(self):

        # N=56, fs=80:
        # theoretical bin 7 = 10 Hz.
        #
        # N=39, fs=65:
        # theoretical bin 15 = 25 Hz.
        cases = (
            (56, 80, 7, "mid"),
            (39, 65, 15, "high"),
        )

        for n, fs, k, expected_band in cases:

            with self.subTest(n=n, fs=fs, k=k):

                _, masks = make_1d_frequency_masks(
                    n,
                    fs,
                    boundaries_hz=SIGNAL_BANDS,
                )

                # Positive and negative frequencies.
                for index in (k, n - k):

                    self.assertTrue(
                        bool(masks[expected_band][index])
                    )

                    for band in BANDS:
                        if band != expected_band:
                            self.assertFalse(
                                bool(masks[band][index])
                            )

                # Test every frequency bin against
                # the independent integer reference.
                indices = torch.arange(n)

                abs_bins = torch.minimum(
                    indices,
                    n - indices,
                )

                scaled = abs_bins * fs

                expected = {
                    "low": scaled < 10 * n,
                    "mid": (
                        (scaled >= 10 * n)
                        & (scaled < 25 * n)
                    ),
                    "high": scaled >= 25 * n,
                }

                for band in BANDS:
                    self.assertTrue(
                        torch.equal(
                            masks[band],
                            expected[band],
                        )
                    )

                # Verify that residual energy at the
                # boundary is assigned to the correct band.
                t = (
                    torch.arange(
                        n,
                        dtype=torch.float64,
                    ) / fs
                ).reshape(-1, 1)

                frequency = k * fs / n

                target = torch.sin(
                    2 * math.pi * frequency * t
                )

                metrics = self.signal_metrics(
                    torch.zeros_like(target),
                    target,
                    fs=fs,
                )

                self.assertAlmostEqual(
                    metrics[
                        f"{expected_band}_error_share"
                    ],
                    1.0,
                    places=10,
                )

    # T15
    def test_15_boundary_tolerance_is_small(self):

        n = 1024
        fs = 1024.0

        # Frequency bins are 10 and 25 Hz,
        # both genuinely below the shifted boundaries.
        _, masks = make_1d_frequency_masks(
            n,
            fs,
            boundaries_hz=(
                10.0 + 1e-10,
                25.0 + 1e-10,
            ),
        )

        self.assertTrue(bool(masks["low"][10]))
        self.assertTrue(bool(masks["mid"][25]))

        # Move the boundaries slightly below the bins.
        _, masks = make_1d_frequency_masks(
            n,
            fs,
            boundaries_hz=(
                10.0 - 1e-10,
                25.0 - 1e-10,
            ),
        )

        self.assertTrue(bool(masks["mid"][10]))
        self.assertTrue(bool(masks["high"][25]))

    # T16
    def test_16_image_boundary_roundoff(self):

        # On a 6x6 grid:
        # radius(1,1) = 1/3
        # radius(2,2) = 2/3
        h, w = 6, 6

        radius, masks = make_2d_frequency_masks(
            (h, w),
            boundaries=IMAGE_BANDS,
        )

        self.assertAlmostEqual(
            radius[1, 1].item(),
            1.0 / 3.0,
            places=14,
        )

        self.assertAlmostEqual(
            radius[2, 2].item(),
            2.0 / 3.0,
            places=14,
        )

        # Test all positive/negative combinations.
        for y in (1, 5):
            for x in (1, 5):
                self.assertTrue(
                    bool(masks["mid"][y, x])
                )

        for y in (2, 4):
            for x in (2, 4):
                self.assertTrue(
                    bool(masks["high"][y, x])
                )

        # Independent integer reference:
        # radius^2 = 2 * (kx^2 + ky^2) / 36
        indices = torch.arange(6)

        abs_bins = torch.minimum(
            indices,
            6 - indices,
        )

        yy, xx = torch.meshgrid(
            abs_bins,
            abs_bins,
            indexing="ij",
        )

        scaled_radius_square = (
            2 * (xx.square() + yy.square())
        )

        expected = {
            "low": scaled_radius_square < 4,
            "mid": (
                (scaled_radius_square >= 4)
                & (scaled_radius_square < 16)
            ),
            "high": scaled_radius_square >= 16,
        }

        for band in BANDS:
            self.assertTrue(
                torch.equal(
                    masks[band],
                    expected[band],
                )
            )

    # T17
    @unittest.skipUnless(
        torch.cuda.is_available(),
        "CUDA unavailable",
    )
    def test_17_boundary_masks_cpu_cuda_exact(self):

        for n, fs in (
            (56, 80.0),
            (39, 65.0),
            (1024, 1024.0),
        ):

            cpu_f, cpu_masks = (
                make_1d_frequency_masks(
                    n,
                    fs,
                    boundaries_hz=SIGNAL_BANDS,
                    device="cpu",
                )
            )

            gpu_f, gpu_masks = (
                make_1d_frequency_masks(
                    n,
                    fs,
                    boundaries_hz=SIGNAL_BANDS,
                    device="cuda",
                )
            )

            self.assertTrue(
                torch.equal(cpu_f, gpu_f.cpu())
            )

            for band in BANDS:
                self.assertTrue(
                    torch.equal(
                        cpu_masks[band],
                        gpu_masks[band].cpu(),
                    )
                )

        for shape in (
            (6, 6),
            (12, 12),
            (7, 9),
            (8, 12),
            (16, 24),
        ):

            cpu_r, cpu_masks = (
                make_2d_frequency_masks(
                    shape,
                    boundaries=IMAGE_BANDS,
                    device="cpu",
                )
            )

            gpu_r, gpu_masks = (
                make_2d_frequency_masks(
                    shape,
                    boundaries=IMAGE_BANDS,
                    device="cuda",
                )
            )

            self.assertTrue(
                torch.equal(cpu_r, gpu_r.cpu())
            )

            for band in BANDS:
                self.assertTrue(
                    torch.equal(
                        cpu_masks[band],
                        gpu_masks[band].cpu(),
                    )
                )

        # T18
    def test_18_invalid_frequency_parameter_types(self):

        invalid_rates = (
            True,
            False,
            "1024",
            None,
            float("nan"),
            float("inf"),
            torch.tensor(1024.0),
        )

        for fs in invalid_rates:

            with self.subTest(sample_rate=fs):

                with self.assertRaises(ValueError):

                    make_1d_frequency_masks(
                        1024,
                        fs,
                        boundaries_hz=SIGNAL_BANDS,
                    )

        invalid_boundaries = (
            None,
            10,
            "10",
            (True, 25.0),
            ("10", 25.0),
            (10.0, float("nan")),
            (10.0, float("inf")),
            (10.0,),
        )

        for boundaries in invalid_boundaries:

            with self.subTest(boundaries=boundaries):

                with self.assertRaises(ValueError):

                    make_1d_frequency_masks(
                        1024,
                        1024.0,
                        boundaries_hz=boundaries,
                    )

        invalid_shapes = (
            None,
            8,
            "88",
            (True, 8),
            (8.0, 8),
            (8,),
            (8, 8, 3),
        )

        for shape in invalid_shapes:

            with self.subTest(shape=shape):

                with self.assertRaises(ValueError):

                    make_2d_frequency_masks(
                        shape,
                        boundaries=IMAGE_BANDS,
                    )

    # T19
    def test_19_invalid_evaluation_parameter_types(self):

        prediction = self.target.clone()
        target = self.target

        for tolerance in (
            True,
            False,
            "1e-12",
            None,
            float("nan"),
            float("inf"),
            -1.0,
            1.0,
        ):

            with self.subTest(tolerance=tolerance):

                with self.assertRaises(ValueError):

                    compute_frequency_metrics(
                        prediction,
                        target,
                        task_type="signal",
                        sample_rate_hz=self.fs,
                        boundaries=SIGNAL_BANDS,
                        relative_energy_tol=tolerance,
                    )

        for normalize in (
            0,
            1,
            "false",
            None,
        ):

            with self.subTest(normalize=normalize):

                with self.assertRaises(ValueError):

                    compute_frequency_metrics(
                        prediction,
                        target,
                        task_type="signal",
                        sample_rate_hz=self.fs,
                        boundaries=SIGNAL_BANDS,
                        normalize=normalize,
                    )

        for task_type in (
            None,
            True,
            1,
            "unknown",
        ):

            with self.subTest(task=task_type):

                with self.assertRaises(ValueError):

                    compute_frequency_metrics(
                        prediction,
                        target,
                        task_type=task_type,
                        sample_rate_hz=self.fs,
                        boundaries=SIGNAL_BANDS,
                    )

    # T20
    def test_20_relative_energy_overflow(self):

        # Both inputs are finite.
        # Their squared energies remain representable,
        # but the ratio of error to target energy
        # exceeds the float64 range.
        target = torch.full(
            (8, 1),
            1e-150,
            dtype=torch.float64,
        )

        prediction = torch.full(
            (8, 1),
            1e150,
            dtype=torch.float64,
        )

        with self.assertRaisesRegex(
            FloatingPointError,
            "low_relative_energy_error",
        ):

            compute_frequency_metrics(
                prediction,
                target,
                task_type="signal",
                sample_rate_hz=1024.0,
                boundaries=SIGNAL_BANDS,
                relative_energy_tol=0.0,
            )

    # T21
    def test_21_total_energy_overflow(self):

        # Finite input, non-finite squared error.
        target = torch.zeros(
            (8, 1),
            dtype=torch.float64,
        )

        prediction = torch.full(
            (8, 1),
            1e200,
            dtype=torch.float64,
        )

        with self.assertRaises(FloatingPointError):

            compute_frequency_metrics(
                prediction,
                target,
                task_type="signal",
                sample_rate_hz=1024.0,
                boundaries=SIGNAL_BANDS,
            )

if __name__ == "__main__":
    unittest.main(verbosity=2)
