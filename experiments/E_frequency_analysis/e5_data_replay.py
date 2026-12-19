"""Versioned data recipe and exact replay verification for E5."""

import json
import math
from pathlib import Path

import torch

from datasets import make_1d_coordinates, make_2d_grid
from training_config import load_config


E5_DATA_IDS = {
    "signal": "e5_mix_3_15_40_v1",
    "image": "e5_coordinate_rgb_v1",
}

E5_BOUNDARIES = {
    "signal": (10.0, 25.0),
    "image": (1.0 / 3.0, 2.0 / 3.0),
}


def make_data_recipe(config):
    """Describe the exact E5 target generator."""

    task = config["experiment"]["task_type"]
    data = config["data"]

    if config["experiment"]["experiment_name"] != (
        "E5_frequency_integration"
    ):
        raise ValueError("Expected an E5 integration run")

    if task not in E5_DATA_IDS:
        raise ValueError("Unsupported E5 task")

    if data["data_id"] != E5_DATA_IDS[task]:
        raise ValueError("Incorrect E5 data_id")

    common = {
        "recipe_version": 1,
        "task_type": task,
        "data_id": data["data_id"],
        "generation_device": "cpu",
        "target_dtype": "float32",
    }

    if task == "signal":

        return {
            **common,
            "generator": "sum_of_three_sines",
            "n": data["n"],
            "sample_rate_hz": data["sample_rate_hz"],
            "time_origin_s": 0.0,
            "frequency_hz": [3.0, 15.0, 40.0],
            "amplitude": [1.0, 0.5, 0.3],
            "phase_rad": [0.0, 0.0, 0.0],
            "coordinate_generator": (
                "datasets.make_1d_coordinates"
            ),
            "operation_order": "left_to_right",
        }

    if data["data_path"] is not None:
        raise ValueError("E5 image must be synthetic")

    if data["normalize"] is not True:
        raise ValueError(
            "E5 image requires normalized targets"
        )

    return {
        **common,
        "generator": "coordinate_based_rgb",
        "grid_shape": list(data["grid_shape"]),
        "normalize": data["normalize"],
        "target_range": [-1.0, 1.0],
        "coordinate_generator": (
            "datasets.make_2d_grid"
        ),
        "axis_order": ["coords[:,0]", "coords[:,1]"],
        "red_scale": 0.6,
        "green_scale": 0.6,
        "blue_scale": 0.4,
        "blue_sine_pi_multiplier": 5.0,
        "blue_cosine_pi_multiplier": 3.0,
    }


def generate_from_recipe(config, recipe):
    """Regenerate inputs without using the public data loader."""

    expected = make_data_recipe(config)

    # Version 1 has fixed generator semantics.
    # Reject inconsistent or unsupported recipes.
    if recipe != expected:
        raise ValueError(
            "Data recipe does not match E5 configuration"
        )

    if recipe["task_type"] == "signal":

        coords, t = make_1d_coordinates(
            n=recipe["n"],
            sample_rate_hz=recipe["sample_rate_hz"],
        )

        f1, f2, f3 = recipe["frequency_hz"]
        a1, a2, a3 = recipe["amplitude"]

        # Preserve the original expression order.
        target = (
            a1 * torch.sin(2 * math.pi * f1 * t)
            + a2 * torch.sin(2 * math.pi * f2 * t)
            + a3 * torch.sin(2 * math.pi * f3 * t)
        ).to(torch.float32)

        return coords, target

    h, w = recipe["grid_shape"]

    coords = make_2d_grid((h, w))

    first_axis = coords[:, 0]
    second_axis = coords[:, 1]

    red = recipe["red_scale"] * first_axis

    green = recipe["green_scale"] * second_axis

    blue = (
        recipe["blue_scale"]
        * torch.sin(
            recipe["blue_sine_pi_multiplier"]
            * math.pi
            * first_axis
        )
        * torch.cos(
            recipe["blue_cosine_pi_multiplier"]
            * math.pi
            * second_axis
        )
    )

    target = torch.stack(
        (red, green, blue),
        dim=-1,
    ).to(torch.float32)

    return coords, target


def require_exact_match(actual, expected, name):
    """Require identical shape, dtype and tensor values."""

    actual = actual.detach().cpu()
    expected = expected.detach().cpu()

    if actual.shape != expected.shape:
        raise ValueError(f"{name}: shape mismatch")

    if actual.dtype != expected.dtype:
        raise ValueError(f"{name}: dtype mismatch")

    if not torch.equal(actual, expected):

        max_error = (
            actual.double() - expected.double()
        ).abs().max().item()

        raise ValueError(
            f"{name}: replay mismatch; "
            f"max_abs_error={max_error}"
        )


def save_replay_files(
    run_dir,
    config,
    coords,
    target,
):
    """Save the actual data used by the training run."""

    run_dir = Path(run_dir)

    recipe = make_data_recipe(config)

    replay_coords, replay_target = (
        generate_from_recipe(config, recipe)
    )

    # Independently regenerate the original inputs.
    require_exact_match(
        replay_coords,
        coords,
        "coordinates",
    )

    require_exact_match(
        replay_target,
        target,
        "target",
    )

    (run_dir / "data_recipe.json").write_text(
        json.dumps(recipe, indent=2),
        encoding="utf-8",
    )

    torch.save(
        {
            "coords": coords.detach().cpu().clone(),
            "target": target.detach().cpu().clone(),
        },
        run_dir / "replay_reference.pt",
    )


def replay_saved_inputs(run_dir):
    """Load saved metadata and verify exact data replay."""

    run_dir = Path(run_dir)

    config = load_config(
        run_dir / "config.yaml"
    )

    recipe = json.loads(
        (run_dir / "data_recipe.json").read_text(
            encoding="utf-8"
        )
    )

    reference = torch.load(
        run_dir / "replay_reference.pt",
        map_location="cpu",
        weights_only=True,
    )

    coords, target = generate_from_recipe(
        config,
        recipe,
    )

    require_exact_match(
        coords,
        reference["coords"],
        "coordinates",
    )

    require_exact_match(
        target,
        reference["target"],
        "target",
    )

    print("Data ID:", recipe["data_id"])
    print("Coordinate shape:", tuple(coords.shape))
    print("Target shape:", tuple(target.shape))
    print("Target dtype:", target.dtype)
    print("Coordinates exact match: PASS")
    print("Target exact match: PASS")
    print("Target max absolute error: 0.0")

    return config, coords, target


def load_replay_boundaries(run_dir, task):
    """Read and verify the saved E5 frequency settings."""

    path = Path(run_dir) / "frequency_config.json"

    frequency_config = json.loads(
        path.read_text(encoding="utf-8")
    )

    boundaries = tuple(
        frequency_config["boundaries"]
    )

    if frequency_config["task_type"] != task:
        raise ValueError("Frequency task mismatch")

    if boundaries != E5_BOUNDARIES[task]:
        raise ValueError("Unexpected E5 boundaries")

    return boundaries