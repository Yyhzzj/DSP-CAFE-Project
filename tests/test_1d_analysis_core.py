"""Numerical tests for independent 1D spectral postprocessing."""

import unittest

import numpy as np

from experiments.E_frequency_analysis.analysis_core import (
    analyze_signal,
    target_frequency_bins,
    wrapped_phase_difference,
)

from signal_data import make_1d_signal


class SpectralAnalysisTests(unittest.TestCase):

    def setUp(self):

        self.n = 1024
        self.fs = 1024.0
        self.t = np.arange(self.n, dtype=np.float64) / self.fs

        self.low = self.sine(3.0)

        self.mix = (
            self.sine(3.0)
            + self.sine(15.0, amplitude=0.5)
            + self.sine(40.0, amplitude=0.3)
        )

    def sine(self, frequency, amplitude=1.0, phase=0.0):

        return amplitude * np.sin(
            2 * np.pi * frequency * self.t + phase
        )

    def analyze(self, prediction, target, frequencies):

        return analyze_signal(
            prediction,
            target,
            sample_rate_hz=self.fs,
            target_frequencies_hz=frequencies,
            phase_min_relative_amplitude=1e-8,
        )

    def assert_partition(self, result):

        total = (
            result["target_frequency_mse_contribution"]
            + result["off_target_mse_contribution"]
        )

        self.assertAlmostEqual(total, result["mse"], places=12)

        self.assertLessEqual(
            result["parseval_error"],
            1e-12,
        )

    def test_01_frequency_bins(self):

        bins, mask = target_frequency_bins(
            1024, 1024.0, (3, 15, 40)
        )

        self.assertEqual(bins, [3, 15, 40])

        self.assertEqual(
            set(np.flatnonzero(mask)),
            {3, 15, 40, 1021, 1009, 984},
        )

    def test_02_exact_prediction(self):

        result = self.analyze(
            self.mix,
            self.mix,
            (3, 15, 40),
        )

        self.assertEqual(result["mse"], 0.0)
        self.assertEqual(result["nmse"], 0.0)

        for row in result["target_frequency_recovery"]:

            self.assertTrue(row["phase_valid"])

            self.assertEqual(
                row["amplitude_relative_error"],
                0.0,
            )

            self.assertEqual(
                row["complex_relative_error"],
                0.0,
            )

            self.assertEqual(row["phase_error_rad"], 0.0)

        self.assert_partition(result)

    def test_03_zero_prediction(self):

        result = self.analyze(
            np.zeros_like(self.low),
            self.low,
            (3,),
        )

        self.assertAlmostEqual(result["mse"], 0.5, places=12)
        self.assertAlmostEqual(result["nmse"], 1.0, places=12)

        row = result["target_frequency_recovery"][0]

        self.assertEqual(row["amplitude_relative_error"], 1.0)
        self.assertFalse(row["phase_valid"])
        self.assertIsNone(row["phase_error_rad"])

        self.assert_partition(result)

    def test_04_half_amplitude(self):

        result = self.analyze(
            0.5 * self.low,
            self.low,
            (3,),
        )

        row = result["target_frequency_recovery"][0]

        self.assertAlmostEqual(result["mse"], 0.125, places=12)

        self.assertAlmostEqual(
            row["amplitude_relative_error"],
            0.5,
            places=12,
        )

        self.assertAlmostEqual(
            row["phase_error_rad"],
            0.0,
            places=12,
        )

        self.assert_partition(result)

    def test_05_quarter_period_phase_shift(self):

        result = self.analyze(
            self.sine(3, phase=np.pi / 2),
            self.low,
            (3,),
        )

        row = result["target_frequency_recovery"][0]

        self.assertAlmostEqual(result["mse"], 1.0, places=12)

        self.assertAlmostEqual(
            row["amplitude_relative_error"],
            0.0,
            places=12,
        )

        self.assertAlmostEqual(
            row["phase_error_deg"],
            90.0,
            places=10,
        )

        self.assertAlmostEqual(
            row["complex_relative_error"],
            np.sqrt(2),
            places=12,
        )

        self.assert_partition(result)

    def test_06_wrapped_phase(self):

        delta = wrapped_phase_difference(
            np.deg2rad(-179),
            np.deg2rad(179),
        )

        self.assertAlmostEqual(
            np.degrees(delta),
            2.0,
            places=10,
        )

    def test_07_off_target_component(self):

        prediction = (
            self.low + self.sine(200, amplitude=0.2)
        )

        result = self.analyze(
            prediction,
            self.low,
            (3,),
        )

        self.assertAlmostEqual(result["mse"], 0.02, places=12)

        self.assertAlmostEqual(
            result["target_frequency_mse_contribution"],
            0.0,
            places=12,
        )

        self.assertAlmostEqual(
            result["off_target_mse_contribution"],
            0.02,
            places=12,
        )

        self.assert_partition(result)

    def test_08_missing_target_frequency(self):

        prediction = (
            self.sine(3)
            + self.sine(15, amplitude=0.5)
        )

        result = self.analyze(
            prediction,
            self.mix,
            (3, 15, 40),
        )

        self.assertAlmostEqual(result["mse"], 0.045, places=12)

        self.assertAlmostEqual(
            result["target_frequency_mse_contribution"],
            0.045,
            places=12,
        )

        self.assert_partition(result)

    def test_09_dc_and_nyquist_residual(self):

        dc = 0.1

        nyquist = 0.2 * (-1.0) ** np.arange(self.n)

        result = self.analyze(
            self.low + dc + nyquist,
            self.low,
            (3,),
        )

        self.assertAlmostEqual(
            result["off_target_mse_contribution"],
            0.05,
            places=12,
        )

        self.assert_partition(result)

    def test_10_low_amplitude_phase_invalid(self):

        result = self.analyze(
            1e-10 * self.low,
            self.low,
            (3,),
        )

        row = result["target_frequency_recovery"][0]

        self.assertFalse(row["phase_valid"])
        self.assertIsNone(row["predicted_phase_rad"])
        self.assertIsNone(row["phase_error_rad"])
        self.assertIsNone(row["phase_error_deg"])

    def test_11_invalid_frequency(self):

        for frequencies in (
            (),
            (0,),
            (512,),
            (3.5,),
            (3, 3),
            (float("nan"),),
        ):

            with self.subTest(frequencies=frequencies):

                with self.assertRaises(ValueError):

                    target_frequency_bins(
                        1024,
                        1024.0,
                        frequencies,
                    )

    def test_12_invalid_signals(self):

        for prediction in (
            np.zeros(10),
            np.zeros((1024, 2)),
            np.full(1024, np.nan),
            np.full(1024, np.inf),
            np.ones(1024, dtype=complex),
        ):

            with self.subTest(shape=prediction.shape):

                with self.assertRaises(ValueError):

                    self.analyze(
                        prediction,
                        self.low,
                        (3,),
                    )

    def test_13_odd_length(self):

        bins, mask = target_frequency_bins(
            9,
            9.0,
            (4,),
        )

        self.assertEqual(bins, [4])

        self.assertEqual(
            set(np.flatnonzero(mask)),
            {4, 5},
        )

    def test_14_public_signal_generator(self):

        _, target = make_1d_signal(
            "signal_mix_3_15_40hz_v1",
            n=1024,
            sample_rate_hz=1024.0,
            device="cpu",
        )

        result = self.analyze(
            target.numpy(),
            target.numpy(),
            (3, 15, 40),
        )

        self.assertAlmostEqual(
            result["target_mean_square"],
            0.67,
            places=7,
        )

        for row, amplitude in zip(
            result["target_frequency_recovery"],
            (1.0, 0.5, 0.3),
        ):

            self.assertAlmostEqual(
                row["target_amplitude"],
                amplitude,
                places=7,
            )

            self.assertAlmostEqual(
                row["target_phase_rad"],
                0.0,
                places=7,
            )

        self.assert_partition(result)


if __name__ == "__main__":
    unittest.main()
