"""Recompute 2D band energy and bin counts with the shared frequency masks.

Reuses metrics.frequency_metrics.make_2d_frequency_masks so the radial
normalization (radius = sqrt(fx^2+fy^2) / sqrt(0.5), unshifted FFT ordering)
matches the public frequency evaluation exactly. Reports per-band bin counts
and the RGB target-energy fraction in each band.

Run from the repo root:

    python -B experiments/C_image_fitting/analyze_image_band_energy.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]

from metrics.frequency_metrics import make_2d_frequency_masks, BANDS

ROOT = Path(__file__).resolve().parents[2]
IMAGES = {
    "04.png": "third_party/CAFE/data/04.png",
    "0891_half.png": "third_party/CAFE/data/0891_half.png",
    "pepper.tiff": "third_party/CAFE/data/pepper.tiff",
}
BOUNDS = (1.0 / 3.0, 2.0 / 3.0)


def band_stats(rgb_uint8, res):
    im = Image.fromarray(rgb_uint8).resize((res, res), Image.Resampling.BILINEAR)
    a = np.asarray(im).astype(np.float64) / 255.0  # [H,W,3] in [0,1]
    t = torch.from_numpy(a).permute(2, 0, 1).float()  # [3,H,W]
    spectrum = torch.fft.fftn(t, dim=(-2, -1), norm="ortho")  # unshifted, ortho
    energy = spectrum.abs().square()
    total = energy.sum().item()
    _, masks = make_2d_frequency_masks((res, res), boundaries=BOUNDS)
    out = []
    for band in BANDS:
        m = masks[band]  # [H,W] bool, FFT ordering
        bin_count = int(m.sum().item())
        band_energy = energy[:, m].sum().item()
        out.append((band, bin_count, band_energy / total * 100.0))
    return out


def main():
    print(f"{'image':16} {'res':>4}  low(bins,%)  mid(bins,%)  high(bins,%)")
    for name, rel in IMAGES.items():
        rgb = np.asarray(Image.open(ROOT / rel).convert("RGB"))
        for res in (256, 512):
            stats = band_stats(rgb, res)
            parts = "  ".join(f"{b} {n}bins {f:.3f}%" for b, n, f in stats)
            print(f"{name:16} {res:>4}  {parts}")


if __name__ == "__main__":
    main()
