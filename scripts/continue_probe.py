"""Continue selected 300-step MSE pilot checkpoints offline; never enter a queue."""
import csv
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.gpu_worker import initial_hash
from train import prepare
from training_config import load_config


def extend(source, rate):
    case = f"256_300_rff_{rate}"
    folder = Path("results") / source / case
    audit = json.loads((folder / "checked.json").read_text())
    checkpoint, = folder.rglob("last_model.pth")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = load_config("configs/pilot_v1/256_rff_mse.yaml")
    cfg["training"].update(learning_rate=rate, eta_min=1e-5)
    trainer, x, y = prepare(cfg)
    if (initial_hash(trainer.model) != audit["initial_hash"] or state["step"] != 300
            or state["scheduler"]["T_max"] != 6000 or audit["kind"] != "pilot"):
        raise ValueError(case)
    trainer.model.load_state_dict(state["model"])
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.scheduler.load_state_dict(state["scheduler"])
    m, _ = trainer._measure(x, y)
    if not math.isclose(m["mse"], state["metrics"]["mse"], rel_tol=1e-6, abs_tol=1e-12):
        raise ValueError("Checkpoint replay mismatch")
    root = Path("results/long04") / case
    root.mkdir(parents=True)
    meta = dict(kind="pilot", source=case, config=cfg, start=300, end=6000,
                T_max=6000, source_commit=audit["commit"], initial_hash=audit["initial_hash"])
    (root / "pilot.json").write_text(json.dumps(meta))
    clip = torch.nn.utils.clip_grad_norm_
    norms = []

    def observe(*args, **kwargs):
        value = clip(*args, **kwargs)
        norms.append(float(value))
        return value

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with (root / "metrics.csv").open("x", newline="") as f, patch.object(
            torch.nn.utils, "clip_grad_norm_", observe):
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["step", "lr", "max_grad_since_eval", "mse", "psnr", "elapsed"])
        for step in range(301, 6001):
            rate_now = trainer.optimizer.param_groups[0]["lr"]
            if not math.isclose(rate_now, 1e-5+(rate-1e-5)*(1+math.cos(math.pi*(step-1)/6000))/2):
                raise ValueError("LR drift")
            trainer._update(x, y)
            trainer.scheduler.step()
            if step % 100 == 0:
                m, _ = trainer._measure(x, y)
                torch.cuda.synchronize()
                w.writerow([step, rate_now, max(norms), m["mse"], m["psnr"],
                            time.perf_counter()-start])
                norms.clear()
                f.flush()
    torch.save(dict(kind="pilot", step=6000, model=trainer.model.state_dict(),
                    optimizer=trainer.optimizer.state_dict(), scheduler=trainer.scheduler.state_dict(),
                    metrics=m), root / "last.pth")
    print(case, m["psnr"], torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    extend("qnew", .005)
    extend("q04", .001)
