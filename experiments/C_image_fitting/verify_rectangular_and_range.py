"""Verify rectangular 2D image fitting and evaluation-scale relationships.

Drives the public training entry (train.prepare + Trainer.fit) as a black box:

1. A non-square RGB image runs end-to-end and its reconstruction keeps the
   correct (H, W) orientation -- no height/width swap.
2. Every logged step satisfies train_mse == 4 * mse and
   psnr == -10 * log10(mse) for normalized 2D targets.
3. An exact (zero-MSE) fit records psnr=null and psnr_reason="mse_zero"
   in summary.json.

Run from the repo root:

    python -B experiments/C_image_fitting/verify_rectangular_and_range.py
"""

import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]

from train import prepare
from training_config import load_config

ROOT = Path(__file__).resolve().parents[2]
HEIGHT, WIDTH = 5, 7  # deliberately non-square


def position_rgb(row: int, col: int) -> tuple[int, int, int]:
    """Distinct per-position colors so a transpose would be obvious."""
    return (40 * row % 256, 60 * col % 256, (17 * row + 31 * col) % 256)


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"FAIL: {message}")
        sys.exit(1)
    print(f"PASS: {message}")


def make_rect_image(path: Path) -> Path:
    image = Image.new("RGB", (WIDTH, HEIGHT))
    image.putdata([position_rgb(r, c) for r in range(HEIGHT) for c in range(WIDTH)])
    image.save(path)
    return path


def rectangular_config(root: Path, image_path: Path, results_root: Path) -> dict:
    cfg = load_config(root / "configs/smoke_tiny.yaml")
    cfg["data"].update(
        data_id="rect_5x7_rgb",
        data_path=str(image_path),
        grid_shape=[HEIGHT, WIDTH],
        normalize=True,
    )
    cfg["output"]["root"] = str(results_root)
    return cfg


def check_scale_relationships(metrics_csv: Path) -> None:
    with metrics_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            mse = float(row["mse"])
            train_mse = float(row["train_mse"])
            psnr = float(row["psnr"])
            check(
                math.isclose(train_mse, 4 * mse, rel_tol=1e-6, abs_tol=1e-12),
                f"step {row['step']}: train_mse {train_mse:.8f} == 4*mse {4 * mse:.8f}",
            )
            check(
                math.isclose(psnr, -10 * math.log10(mse), rel_tol=1e-6, abs_tol=1e-9),
                f"step {row['step']}: psnr {psnr:.8f} == -10*log10(mse) {-10 * math.log10(mse):.8f}",
            )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        image_path = make_rect_image(tmp / "rect.png")
        cfg = rectangular_config(ROOT, image_path, tmp / "results")

        trainer, coords, target = prepare(cfg)
        check(coords.shape == (HEIGHT * WIDTH, 2), f"coords shape {tuple(coords.shape)}")
        check(target.shape == (HEIGHT * WIDTH, 3), f"target shape {tuple(target.shape)}")

        trainer.fit(coords, target)
        check(trainer.output_dir is not None and trainer.output_dir.is_dir(),
              "run directory created")

        summary = json.loads((trainer.output_dir / "summary.json").read_text())
        check(summary["status"] == "completed", "rectangular run completed")
        check(summary["data_id"] == "rect_5x7_rgb", "rectangular data_id recorded")

        with Image.open(trainer.output_dir / "reconstruction.png") as recon:
            recon.load()
            check(recon.size == (WIDTH, HEIGHT),
                  f"reconstruction.png size {recon.size} == {(WIDTH, HEIGHT)} (no H/W swap)")

        check_scale_relationships(trainer.output_dir / "metrics.csv")

        # Exact (zero-MSE) fit: a zeroed model reproduces the zero target exactly.
        cfg2 = rectangular_config(ROOT, image_path, tmp / "results")
        trainer2, coords2, target2 = prepare(cfg2)
        with torch.no_grad():
            for param in trainer2.model.parameters():
                param.zero_()
        trainer2.fit(coords2, torch.zeros_like(target2))
        final = json.loads((trainer2.output_dir / "summary.json").read_text())["final"]
        check(final["mse"] == 0, "exact fit final mse == 0")
        check(final["psnr"] is None, "exact fit final psnr is null")
        check(final["psnr_reason"] == "mse_zero", "exact fit psnr_reason == mse_zero")
        check(final["exact_match"] is True, "exact fit exact_match == True")

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
