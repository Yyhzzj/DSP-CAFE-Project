"""Integration tests using synthetic records in temporary directories.

No real training is performed. Synthetic records are never retained
as project experiment results.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from signal_data import SIGNAL_SPECS

from experiments.E_frequency_analysis.replay_1d import (
    compare_metric,
)

from experiments.E_frequency_analysis.analyze_1d_results import (
    verify_report_identity,
)

from experiments.E_frequency_analysis.summarize_1d_results import (
    MODELS,
    CHECKPOINTS,
    RUN_METRICS,
    FREQUENCY_METRICS,
    aggregate,
    read_csv,
    write_csv,
)

HAS_MATPLOTLIB = (
    importlib.util.find_spec("matplotlib") is not None
)


SEEDS = (42, 43, 44)


def create_fixture(
    directory,
    *,
    missing_run=False,
    failed_pair=False,
):

    directory.mkdir(parents=True)

    run_rows = []
    freq_rows = []
    audit = []
    pairs = []

    low_id = "signal_low_3hz_v1"

    for model in MODELS:

        for data_id, components in SIGNAL_SPECS.items():

            for seed in SEEDS:

                if (
                    missing_run
                    and model == "mlp"
                    and data_id == low_id
                    and seed == 43
                ):
                    continue

                run_id = (
                    f"synthetic_{model}_{data_id}_{seed}"
                )

                value = float(seed - 41)

                pair_status = (
                    "FAIL"
                    if failed_pair
                    and model == "mlp"
                    and data_id == low_id
                    and seed == 42
                    else "PASS"
                )

                pairs.append({
                    "job_id": run_id,
                    "run_id": run_id,
                    "same_step": "True",
                    "target_equal": "True",
                    "prediction_equal": (
                        "True" if pair_status == "PASS"
                        else "False"
                    ),
                    "status": pair_status,
                })

                for checkpoint in CHECKPOINTS:

                    base = {
                        "job_id": run_id,
                        "run_id": run_id,
                        "model": model,
                        "data_id": data_id,
                        "seed": seed,
                        "checkpoint": checkpoint,
                        "step": 6000,
                    }

                    run_rows.append({
                        **base,
                        "kind": "formal",
                        "replay_passed": "True",
                        **{
                            metric: value
                            for metric in RUN_METRICS
                        },
                    })

                    audit.append({
                        "run_id": run_id,
                        "checkpoint": checkpoint,
                        "status": "PASS",
                    })

                    for component in components:

                        freq_rows.append({
                            **base,
                            "frequency_hz": float(component[0]),
                            "phase_valid": "True",
                            **{
                                metric: value
                                for metric in FREQUENCY_METRICS
                            },
                        })

    write_csv(
        directory / "run_level_metrics.csv",
        run_rows,
    )

    write_csv(
        directory / "target_frequency_recovery.csv",
        freq_rows,
    )

    write_csv(
        directory / "analysis_audit.csv",
        audit,
    )

    write_csv(
        directory / "checkpoint_pair_checks.csv",
        pairs,
    )


class PostprocessIntegrationTests(unittest.TestCase):

    def test_01_replay_exact_match(self):

        r = compare_metric(
            0.125,
            0.125,
            rtol=1e-6,
            atol=1e-12,
        )

        self.assertTrue(r["passed"])
        self.assertEqual(r["absolute_difference"], 0)

    def test_02_replay_mismatch(self):

        r = compare_metric(
            0.2,
            0.1,
            rtol=1e-6,
            atol=1e-12,
        )

        self.assertFalse(r["passed"])

    def test_03_wrong_identity_rejected(self):

        row = {
            "run_id": "expected_run",
            "model": "mlp",
            "data_id": "signal_low_3hz_v1",
            "seed": "42",
            "kind": "pilot",
            "actual_commit": "test_commit",
        }

        report = {
            "run_id": "wrong_run",
            "model": "mlp",
            "data_id": "signal_low_3hz_v1",
            "seed": 42,
            "experiment_kind": "pilot",
            "training_git_commit": "test_commit",
        }

        with self.assertRaises(ValueError):

            verify_report_identity(row, report)

    def test_04_failed_checkpoint_pair_rejected(self):

        with tempfile.TemporaryDirectory() as temp:

            root = Path(temp)

            create_fixture(
                root / "input",
                failed_pair=True,
            )

            with self.assertRaisesRegex(
                ValueError,
                "Checkpoint pair validation failed",
            ):

                aggregate(
                    root / "input",
                    root / "output",
                    kind="formal",
                    seeds=SEEDS,
                )

    def test_05_three_seed_end_to_end(self):

        with tempfile.TemporaryDirectory() as temp:

            root = Path(temp)

            create_fixture(root / "input")

            aggregate(
                root / "input",
                root / "output",
                kind="formal",
                seeds=SEEDS,
            )

            run_stats = read_csv(
                root / "output/group_statistics.csv"
            )

            freq_stats = read_csv(
                root / "output/frequency_statistics.csv"
            )

            self.assertEqual(len(run_stats), 180)
            self.assertEqual(len(freq_stats), 160)

            for row in run_stats + freq_stats:

                self.assertEqual(row["n_valid"], "3")

                self.assertEqual(
                    row["status"],
                    "COMPLETE",
                )

                self.assertAlmostEqual(
                    float(row["mean"]),
                    2.0,
                )

                self.assertAlmostEqual(
                    float(row["sample_sd"]),
                    1.0,
                )

    def test_06_missing_formal_seed(self):

        with tempfile.TemporaryDirectory() as temp:

            root = Path(temp)

            create_fixture(
                root / "input",
                missing_run=True,
            )

            aggregate(
                root / "input",
                root / "output",
                kind="formal",
                seeds=SEEDS,
            )

            result = read_csv(
                root / "output/group_statistics.csv"
            )

            selected = [
                row for row in result
                if row["model"] == "mlp"
                and row["data_id"] == "signal_low_3hz_v1"
            ]

            self.assertEqual(len(selected), 18)

            for row in selected:

                self.assertEqual(row["n_valid"], "2")

                self.assertEqual(row["missing_seeds"], "43")

                self.assertEqual(
                    row["status"],
                    "INCOMPLETE",
                )

                self.assertAlmostEqual(
                    float(row["mean"]),
                    2.0,
                )

                self.assertAlmostEqual(
                    float(row["sample_sd"]),
                    2 ** 0.5,
                )

    @unittest.skipUnless(
        HAS_MATPLOTLIB,
        "Optional plotting dependency matplotlib is not installed",
    )
    def test_07_three_seed_plot_generation(self):

        from experiments.E_frequency_analysis.plot_1d_analysis import (
            plot_all,
        )

        with tempfile.TemporaryDirectory() as temp:

            root = Path(temp)

            create_fixture(root / "input")

            aggregate(
                root / "input",
                root / "statistics",
                kind="formal",
                seeds=SEEDS,
            )

            plot_all(
                root / "statistics",
                root / "figures",
                kind="formal",
                checkpoint="last",
            )

            figures = list(
                (root / "figures").glob("*.png")
            )

            self.assertEqual(len(figures), 3)

            for figure in figures:

                self.assertGreater(
                    figure.stat().st_size,
                    0,
                )


if __name__ == "__main__":
    unittest.main()
