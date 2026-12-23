"""Offline RGB target energy with public masks. Boundaries are exploratory."""
import csv
from pathlib import Path

import torch

from datasets import load_image
from metrics.frequency_metrics import make_2d_frequency_masks


def measure():
    for size in (256, 512):
        shape = (size, size)
        radius, masks = make_2d_frequency_masks(shape, boundaries=(1/3, 2/3))
        if not (sum(masks.values()) == 1).all() or radius.max() != 1:
            raise ValueError("Incomplete grid")
        for image in ("04.png", "0891_half.png", "pepper.tiff"):
            x, _ = load_image(Path("third_party/CAFE/data") / image,
                              size=shape, normalize=True, device="cpu")
            x = x.double() / 2 + .5
            power = torch.fft.fft2(x, norm="ortho").abs().square().sum(0)
            for dc in ("included", "excluded"):
                valid = torch.ones_like(power, dtype=torch.bool)
                if dc == "excluded":
                    valid[0, 0] = False
                    x = x - x.mean((-2, -1), keepdim=True)
                total = power[valid].sum()
                torch.testing.assert_close(total, x.square().sum(), atol=1e-8, rtol=1e-10)
                for band, mask in masks.items():
                    n = int((mask & valid).sum())
                    energy = float(power[mask & valid].sum())
                    yield dict(image=image, size=size, dc=dc, band=band, bins=n,
                               bin_percent=100*n/int(valid.sum()), energy=energy,
                               total=float(total), energy_percent=100*energy/float(total))


if __name__ == "__main__":
    rows = list(measure())
    with Path("results/energy.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
