"""Verify best-step reconstruction and paired-comparison conditions.

Drives the public training entry (train.prepare + Trainer.fit) as a black box:

1. reconstruction.png / residual.png come from the highest-PSNR evaluation step
   (earliest on ties), matching best_model.pth after reload element for element.
2. Paired comparison runs fix the same grid, coordinate order, seed and frozen
   RFF buffers, and each run re-initializes its optimizer and scheduler.

Run from the repo root:

    python -B experiments/C_image_fitting/verify_best_reconstruction_and_paired.py
"""

import json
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


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"FAIL: {message}")
        sys.exit(1)
    print(f"PASS: {message}")


def best_index(history: list[dict]) -> int:
    # Highest PSNR; max() keeps the first (earliest) entry on ties.
    return max(range(len(history)), key=lambda i: history[i]["psnr"])


def assert_images_match_best(path: Path, trainer, x, y, summary: dict, grid: list[int]) -> None:
    state = torch.load(path / "best_model.pth", weights_only=True)
    trainer.model.load_state_dict(state["model"])
    check(state["step"] == summary["best"]["step"], "best_model.pth step == summary best.step")
    pred = trainer.model(x).detach()
    height, width = grid
    for name, values in (("reconstruction", pred / 2 + 0.5), ("residual", (pred - y).abs() / 2)):
        with Image.open(path / f"{name}.png") as image:
            check((image.mode, image.size) == ("RGB", (width, height)),
                  f"{name}.png is RGB {(width, height)}")
            for k, color in enumerate(values):
                expected = tuple((color.clamp(0, 1) * 255).round().int().tolist())
                if image.getpixel((k % width, k // width)) != expected:
                    check(False, f"{name}.png pixel {k} matches best prediction")
                    return
            check(True, f"{name}.png matches best prediction element-for-element")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # ---- Part A: best step is not the last step ----
        cfg = load_config(ROOT / "configs/smoke_tiny.yaml")
        cfg["output"]["root"] = str(tmp / "results")
        cfg["device"]["device"] = "cpu"
        cfg["training"].update(optimizer="sgd", learning_rate=6.0,
                               scheduler=None, grad_clip=None, num_steps=1)
        grid = cfg["data"]["grid_shape"]

        trainer, x, y = prepare(cfg)
        with torch.no_grad():
            for p in trainer.model.parameters():
                p.zero_()
        target = torch.ones_like(y)
        history = trainer.fit(x, target)
        check(history[0]["psnr"] > history[-1]["psnr"],
              f"best (step 0 psnr {history[0]['psnr']:.4f}) beats last "
              f"(step {history[-1]['step']} psnr {history[-1]['psnr']:.4f})")

        summary = json.loads((trainer.output_dir / "summary.json").read_text())
        b = best_index(history)
        check(summary["best"]["step"] == history[b]["step"],
              f"summary best.step {summary['best']['step']} == max-PSNR step {history[b]['step']}")
        assert_images_match_best(trainer.output_dir, trainer, x, target, summary, grid)

        # ---- Part B: paired comparison conditions ----
        cfg2 = load_config(ROOT / "configs/smoke_tiny.yaml")
        cfg2["output"]["root"] = str(tmp / "results")
        cfg2["device"]["device"] = "cpu"
        ta, xa, ya = prepare(cfg2)
        tb, xb, yb = prepare(cfg2)
        check(torch.equal(xa, xb), "same seed -> identical coordinate grid")
        check(torch.equal(ya, yb), "same seed -> identical target")
        for (na, pa), (nb, pb) in zip(ta.model.named_parameters(), tb.model.named_parameters()):
            check(torch.equal(pa, pb), f"same seed -> identical init for {na}")
        check(ta.optimizer is not tb.optimizer, "each run gets its own optimizer")
        check(ta.optimizer.state == {} and tb.optimizer.state == {},
              "each run re-initializes optimizer (empty state)")
        check(ta.optimizer.param_groups[0]["lr"] == cfg2["training"]["learning_rate"],
              "optimizer starts at configured learning rate")

        # ---- Part C: frozen RFF buffers in official_cafe ----
        cfg3 = load_config(ROOT / "configs/smoke_cafe.yaml")
        cfg3["output"]["root"] = str(tmp / "results")
        cfg3["device"]["device"] = "cpu"
        cfg3["training"]["num_steps"] = 1
        cafe, xc, yc = prepare(cfg3)
        frozen = {n: p.detach().clone()
                  for n, p in cafe.model.named_parameters() if not p.requires_grad}
        check(len(frozen) > 0, f"official_cafe has frozen parameters ({len(frozen)} tensor(s))")
        check(sum(p.numel() for p in cafe.model.parameters() if p.requires_grad)
              < sum(p.numel() for p in cafe.model.parameters()),
              "trainable < total parameters (RFF is frozen)")
        cafe.fit(xc, yc)
        current = dict(cafe.model.named_parameters())
        for n, initial in frozen.items():
            check(torch.equal(current[n], initial), f"frozen parameter {n} unchanged after training")

        cafe2, _, _ = prepare(cfg3)
        current2 = dict(cafe2.model.named_parameters())
        for n in frozen:
            check(torch.equal(current[n], current2[n]),
                  f"same seed -> identical frozen buffer {n}")

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
