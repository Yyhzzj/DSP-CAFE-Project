"""Absolute RGB energies at every evaluation, in public unit-range conventions."""
import csv
import io
import math

import torch

from datasets import load_image
from metrics.frequency_metrics import make_2d_frequency_masks
from scripts.check_data import ROOT, require


def energy_csv(run, cfg):
    d = cfg["data"]
    shape = tuple(d["grid_shape"])
    rgb, _ = load_image(ROOT / d["data_path"], size=shape, normalize=True, device="cpu")
    power = torch.fft.fft2((rgb / 2 + .5).double(), norm="ortho").abs().square()
    _, masks = make_2d_frequency_masks(shape, boundaries=tuple(
        cfg["evaluation"]["frequency"]["boundaries"]))
    target = {b: float(power[:, mask].sum()) for b, mask in masks.items()}
    with (run / "metrics.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    training = cfg["training"]
    steps = set(range(0, training["num_steps"] + 1, training["log_interval"]))
    require([int(r["step"]) for r in rows] == sorted(steps | {training["num_steps"]}),
            "Missing evaluation points")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("step psnr mse band target_energy residual_energy relative_error".split())
    for row in rows:
        total = 0.
        for band, energy in target.items():
            residual = float(row[band + "_mse_contribution"]) * rgb.numel()
            relative = row[band + "_relative_energy_error"]
            require(math.isfinite(residual) and residual >= 0, "Invalid residual")
            if energy >= sum(target.values()) * cfg["evaluation"]["frequency"]["relative_energy_tol"]:
                require(relative and math.isclose(float(relative)*energy, residual,
                        rel_tol=1e-6, abs_tol=1e-12), "Relative error mismatch")
            writer.writerow([row["step"], row["psnr"], row["mse"], band, energy, residual, relative])
            total += residual
        require(math.isclose(total / rgb.numel(), float(row["mse"]), rel_tol=2e-5,
                             abs_tol=1e-12), "MSE mismatch")
    return out.getvalue().encode()
