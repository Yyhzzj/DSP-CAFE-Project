"""Regression tests for versioned E5 data replay."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from experiments.E_frequency_analysis.smoke_frequency_trainer import (
    make_config,
    make_signal,
    make_image,
)

from experiments.E_frequency_analysis.e5_data_replay import (
    E5_DATA_IDS,
    make_data_recipe,
    generate_from_recipe,
    save_replay_files,
    replay_saved_inputs,
)


class E5DataReplayTests(unittest.TestCase):

    def prepare_run(self, run_dir, task):

        config = make_config(task)

        config["data"]["data_id"] = (
            E5_DATA_IDS[task]
        )

        if task == "signal":
            coords, target = make_signal()
        else:
            coords, target = make_image()

        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(
                config,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        save_replay_files(
            run_dir,
            config,
            coords,
            target,
        )

        return config, coords, target

    # R01
    def test_01_exact_signal_and_image_replay(self):

        for task in ("signal", "image"):

            with self.subTest(task=task):

                with tempfile.TemporaryDirectory() as tmp:

                    run_dir = Path(tmp)

                    config, coords, target = (
                        self.prepare_run(
                            run_dir,
                            task,
                        )
                    )

                    loaded, replay_coords, replay_target = (
                        replay_saved_inputs(run_dir)
                    )

                    self.assertEqual(
                        loaded,
                        config,
                    )

                    self.assertEqual(
                        replay_coords.dtype,
                        coords.dtype,
                    )

                    self.assertEqual(
                        replay_target.dtype,
                        target.dtype,
                    )

                    self.assertTrue(
                        torch.equal(
                            coords,
                            replay_coords,
                        )
                    )

                    self.assertTrue(
                        torch.equal(
                            target,
                            replay_target,
                        )
                    )

    # R02
    def test_02_reject_public_data_ids(self):

        for task in ("signal", "image"):

            with self.subTest(task=task):

                # Original public config IDs.
                config = make_config(task)

                with self.assertRaises(ValueError):

                    make_data_recipe(config)

    # R03
    def test_03_reject_modified_recipe(self):

        with tempfile.TemporaryDirectory() as tmp:

            run_dir = Path(tmp)

            self.prepare_run(
                run_dir,
                "signal",
            )

            recipe_path = (
                run_dir / "data_recipe.json"
            )

            recipe = json.loads(
                recipe_path.read_text(
                    encoding="utf-8"
                )
            )

            # Deliberately change one frequency.
            recipe["frequency_hz"][0] = 4.0

            recipe_path.write_text(
                json.dumps(recipe),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):

                replay_saved_inputs(run_dir)

    # R04
    def test_04_detect_modified_reference(self):

        with tempfile.TemporaryDirectory() as tmp:

            run_dir = Path(tmp)

            self.prepare_run(
                run_dir,
                "image",
            )

            path = (
                run_dir / "replay_reference.pt"
            )

            reference = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )

            # Deliberately corrupt one target element.
            reference["target"][0, 0] += 0.01

            torch.save(
                reference,
                path,
            )

            with self.assertRaises(ValueError):

                replay_saved_inputs(run_dir)


if __name__ == "__main__":
    unittest.main(verbosity=2)