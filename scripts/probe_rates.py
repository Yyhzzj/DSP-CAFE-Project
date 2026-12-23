"""CUDA-only 04.png pilot. Run each stage once per fresh output directory."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.gpu_worker import initial_hash
from train import prepare
from training_config import load_config

MODELS = ["rff", "cafe", "cafe_plus"]


def run(root, size, steps, model, lr):
    case = f"{size}_{steps}_{model}_{lr}"
    folder = root / case
    folder.mkdir(parents=True)
    cfg = load_config(f"configs/pilot_v1/{size}_{model}_mse.yaml")
    cfg["output"]["root"] = str(folder)
    cfg["experiment"]["experiment_name"] = "probe04"
    cfg["training"].update(num_steps=steps, learning_rate=lr, eta_min=1e-5,
                           log_interval=1 if steps == 20 else 10)
    trainer, x, y = prepare(cfg)
    trainer.scheduler.T_max = 6000
    state = initial_hash(trainer.model)
    meta = dict(kind="pilot", initial_hash=state, T_max=6000, status="started",
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (folder / "probe.json").write_text(json.dumps(meta))
    early = []
    clip = torch.nn.utils.clip_grad_norm_
    with (folder / "updates.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "lr", "grad_norm"])
        norms = []

        def observe(*args, **kwargs):
            if len(norms) < 20:
                with torch.no_grad():
                    early.append(float((trainer.model(x) - y).square().mean()) / 4)
            norm = float(clip(*args, **kwargs))
            rate = trainer.optimizer.param_groups[0]["lr"]
            expected = 1e-5 + (lr - 1e-5) * (1 + math.cos(math.pi * len(norms) / 6000)) / 2
            if not math.isfinite(norm) or not math.isclose(rate, expected):
                raise ArithmeticError("Invalid gradient or schedule")
            norms.append(norm)
            writer.writerow([len(norms), rate, norm])
            return norm

        with patch.object(torch.nn.utils, "clip_grad_norm_", observe):
            history = trainer.fit(x, y)
    if len(norms) != steps or not all(math.isfinite(row[k]) for row in history
                                      for k in ("mse", "psnr")):
        raise ArithmeticError(case)
    mse = [r["mse"] for r in history]
    k = mse.index(min(mse))
    meta.update(early=early, status="finite", nonfinite=False, max_grad=max(norms),
                post_best_peak=max(mse[k:]), final_best=mse[-1]/min(mse),
                jumps=sum(b > 2*a for a, b in zip(mse, mse[1:])))
    (folder / "checked.json").write_text(json.dumps(meta))
    print(case, *[round(v, 6) for v in (mse[0], max(mse), mse[-1], max(norms))],
          meta["jumps"], flush=True)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("size", type=int, choices=[256, 512])
    parser.add_argument("steps", type=int, choices=[300])
    args = parser.parse_args()
    image = Path("third_party/CAFE/data/04.png")
    if hashlib.sha256(image.read_bytes()).hexdigest() != (
            "0f8447d16f3ca8bf1e0d3b11d6b589c1d382e489b04c346ed40619a29599e313"):
        raise ValueError("Unexpected image")
    for name in MODELS + ["mlp", "rff_chebyshev"]:
        rates = [.005, .01]
        if args.size == 512 and name in ("mlp", "rff_chebyshev"):
            rates += [.001, .02]
        ref = json.loads((Path("results/q04") / f"256_300_{name}_0.001" / "checked.json").read_text())
        for rate in rates:
            if run(args.root, args.size, 300, name, rate) != ref["initial_hash"]:
                raise ValueError("Unpaired initialization")
