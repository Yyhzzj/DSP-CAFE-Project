"""Tests for multi-seed result aggregation."""

import unittest

from experiments.E_frequency_analysis.summarize_1d_results import (
    summarize_values,
    index_records,
)


class SeedStatisticsTests(unittest.TestCase):

    def test_01_single_seed(self):

        r = summarize_values(
            {42: 0.1},
            (42,),
        )

        self.assertAlmostEqual(r["mean"], 0.1)
        self.assertIsNone(r["sample_sd"])
        self.assertEqual(r["n_valid"], 1)
        self.assertEqual(r["status"], "COMPLETE")

    def test_02_three_seeds(self):

        r = summarize_values(
            {42: 1.0, 43: 2.0, 44: 3.0},
            (42, 43, 44),
        )

        self.assertAlmostEqual(r["mean"], 2.0)
        self.assertAlmostEqual(r["sample_sd"], 1.0)
        self.assertEqual(r["n_valid"], 3)

    def test_03_missing_seed(self):

        r = summarize_values(
            {42: 1.0, 44: 3.0},
            (42, 43, 44),
        )

        self.assertEqual(r["n_valid"], 2)
        self.assertEqual(r["missing_seeds"], "43")
        self.assertEqual(r["status"], "INCOMPLETE")

    def test_04_undefined_metric(self):

        r = summarize_values(
            {42: 1.0, 43: None, 44: 3.0},
            (42, 43, 44),
        )

        self.assertEqual(r["n_valid"], 2)
        self.assertEqual(r["undefined_seeds"], "43")
        self.assertEqual(r["status"], "UNDEFINED_VALUES")

    def test_05_empty_group(self):

        r = summarize_values(
            {},
            (42, 43, 44),
        )

        self.assertIsNone(r["mean"])
        self.assertIsNone(r["sample_sd"])
        self.assertEqual(r["n_valid"], 0)
        self.assertEqual(r["status"], "INCOMPLETE")

    def test_06_unexpected_seed(self):

        with self.assertRaises(ValueError):

            summarize_values(
                {99: 0.5},
                (42, 43, 44),
            )

    def test_07_non_finite_metric(self):

        for value in (float("nan"), float("inf"), -1):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    summarize_values(
                        {42: value},
                        (42,),
                    )

    def test_08_duplicate_run(self):

        rows = [
            {"model": "mlp", "seed": "42"},
            {"model": "mlp", "seed": "42"},
        ]

        with self.assertRaises(ValueError):

            index_records(
                rows,
                ("model",),
                (42,),
            )

    def test_09_separate_checkpoint_groups(self):

        rows = [
            {
                "model": "mlp",
                "seed": "42",
                "checkpoint": "best",
            },
            {
                "model": "mlp",
                "seed": "42",
                "checkpoint": "last",
            },
        ]

        groups = index_records(
            rows,
            ("model", "checkpoint"),
            (42,),
        )

        self.assertEqual(len(groups), 2)

    def test_10_duplicate_expected_seed(self):

        with self.assertRaises(ValueError):

            summarize_values(
                {42: 0.5},
                (42, 42),
            )


if __name__ == "__main__":
    unittest.main()
