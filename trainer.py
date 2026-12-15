"""Model-independent, full-grid regression with update-aligned evaluation."""

import csv
import json
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
import torchvision
import yaml
from torch import Tensor, nn

from datasets import make_2d_grid

ROOT = Path(__file__).resolve().parent


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _validate_pair(prediction: Tensor, target: Tensor) -> None:
    if (prediction.shape != target.shape or prediction.device != target.device
            or prediction.dtype != target.dtype or target.dtype != torch.float32):
        raise ValueError("Prediction and target must match in shape, device and float32 dtype")


@torch.no_grad()
def evaluate(prediction: Tensor, target: Tensor, *, task_type: str, normalize: bool = False,
             reference_peak: float | None = None) -> dict:
    """Report both training-scale and evaluation-scale errors at the same weights."""
    _validate_pair(prediction, target)
    if task_type not in ("image", "signal"):
        raise ValueError("Unknown task_type")
    channels = 3 if task_type == "image" else 1
    if target.ndim != 2 or not target.numel() or target.shape[1] != channels:
        raise ValueError(f"Expected nonempty [N,{channels}] targets")
    train_mse = nn.functional.mse_loss(prediction, target).item()
    if not math.isfinite(train_mse):
        raise FloatingPointError("Non-finite evaluation MSE")
    if task_type == "signal":
        if reference_peak is not None:
            if not math.isfinite(reference_peak) or reference_peak <= 0:
                raise ValueError("reference_peak must be finite and positive")
            psnr = (20 * math.log10(reference_peak) - 10 * math.log10(train_mse)
                    if train_mse else math.inf)
            return dict(train_mse=train_mse, mse=train_mse, psnr=psnr,
                        psnr_reason=None, exact_match=train_mse == 0)
        return dict(train_mse=train_mse, mse=train_mse, psnr=None,
                    psnr_reason="no_reference_peak", exact_match=train_mse == 0)
    if not ((target >= (-1 if normalize else 0)) & (target <= 1)).all():
        raise ValueError("Image target outside configured range")
    if normalize:
        prediction, target = prediction / 2 + 0.5, target / 2 + 0.5
    mse = nn.functional.mse_loss(prediction, target)
    # Match the official image demo: no clipping, epsilon or integer quantization.
    psnr = (-10 * torch.log10(mse)).item()
    value = mse.item()
    return dict(train_mse=train_mse, mse=value, psnr=psnr,
                psnr_reason=None, exact_match=value == 0)


def _json_row(row: dict) -> dict:
    if row.get("psnr") == math.inf:
        return {**row, "psnr": None, "psnr_reason": "exact_match"}
    return row


class Trainer:
    """Fit one ordered coordinate table. Each fit creates a separate run directory."""

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 criterion: nn.Module, config: dict,
                 scheduler: torch.optim.lr_scheduler.LRScheduler | None = None):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.config = config
        self.exp = config["experiment"]
        self.task = self.exp["task_type"]
        self.data = config["data"]
        self.options = config["training"]
        self.output_dir: Path | None = None

    def _check_grid(self, coords: Tensor, target: Tensor) -> None:
        if self.task == "image":
            expected = make_2d_grid(self.data["grid_shape"], device=coords.device)
            channels = 3
        else:
            expected = torch.linspace(-1, 1, self.data["n"], device=coords.device,
                                      dtype=torch.float32).unsqueeze(1)
            channels = 1
        if (coords.shape != expected.shape or coords.dtype != torch.float32
                or not torch.allclose(coords, expected)):
            raise ValueError("Expected the complete ordered coordinate grid")
        if (target.shape != (len(coords), channels) or target.device != coords.device
                or target.dtype != torch.float32 or not torch.isfinite(target).all()):
            raise ValueError("Invalid target shape, device, dtype or values")

    def _start_run(self, device: torch.device) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
        name = (f"{stamp}_smoke_{self.task}_{self.config['model']['name']}_mse_"
                f"s{self.exp['seed']}_{self.exp['experiment_name']}_{uuid4().hex[:8]}")
        path = Path(self.exp["output_dir"]) / name
        path.mkdir(parents=True, exist_ok=False)
        self.output_dir = path
        snapshot = {**self.config, "device": {"device": device.type}}
        (path / "config.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
        _write_json(path / "environment.json", {
            "python": platform.python_version(), "torch": str(torch.__version__),
            "torchvision": torchvision.__version__, "numpy": np.__version__, "pyyaml": yaml.__version__,
            "cuda_build": torch.version.cuda, "device": str(device),
            "requested_device": self.config["device"]["device"],
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "git_commit": _git("rev-parse", "HEAD"),
            "git_tracked_changes": _git("status", "--porcelain", "-uno"),
            "cafe_commit": _git("-C", "third_party/CAFE", "rev-parse", "HEAD"),
            "model_class": type(self.model).__name__, "criterion": type(self.criterion).__name__,
            "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in self.model.parameters()),
        })
        return path

    def _save(self, path: Path, row: dict) -> None:
        state = {
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "step": row["step"], "seed": self.exp["seed"], "metrics": row,
            "model_config": self.config["model"],
        }
        temp = path.with_suffix(".pth.tmp")
        torch.save(state, temp)
        temp.replace(path)

    @torch.no_grad()
    def _measure(self, coords: Tensor, target: Tensor) -> dict:
        self.model.eval()
        return evaluate(self.model(coords), target, task_type=self.task,
                        normalize=self.data.get("normalize", False),
                        reference_peak=self.data.get("reference_peak"))

    def _update(self, coords: Tensor, target: Tensor) -> None:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        prediction = self.model(coords)
        _validate_pair(prediction, target)
        loss = self.criterion(prediction, target)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise FloatingPointError("Training loss must be a finite scalar")
        loss.backward()
        clip = self.options["grad_clip"]
        nn.utils.clip_grad_norm_(self.model.parameters(), clip if clip is not None else math.inf,
                                 error_if_nonfinite=True)
        self.optimizer.step()

    def fit(self, coords: Tensor, target: Tensor) -> list[dict]:
        """Log step zero and post-update metrics, including the final update."""
        self._check_grid(coords, target)
        path = self._start_run(coords.device)
        steps = self.options["num_steps"]
        history = []
        best = None
        completed = 0
        elapsed = 0.0

        def now() -> float:
            if coords.is_cuda:
                torch.cuda.synchronize(coords.device)
            return perf_counter()

        try:
            with (path / "history.csv").open("x", encoding="utf-8", newline="") as stream:
                start = now()
                for step in range(steps + 1):
                    lr = self.optimizer.param_groups[0]["lr"]
                    if step:
                        self._update(coords, target)
                        completed = step
                        if self.scheduler is not None:
                            self.scheduler.step()
                    if step != steps and step % self.options["log_interval"]:
                        continue

                    metrics = self._measure(coords, target)
                    elapsed += now() - start
                    row = dict(step=step, **metrics, learning_rate=lr, elapsed_time=elapsed)
                    history.append(row)
                    if step == 0:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    if best is None or (
                        row["psnr"] > best["psnr"] if self.task == "image"
                        else row["mse"] < best["mse"]
                    ):
                        self._save(path / "best_model.pth", row)
                        best = row
                    start = now()

            self._save(path / "last_model.pth", history[-1])
            _write_json(path / "metrics.json", {
                "status": "completed", "final": _json_row(history[-1]), "best": _json_row(best),
                "selection": "max_psnr" if self.task == "image" else "min_mse",
            })
        except (Exception, KeyboardInterrupt) as error:
            _write_json(path / "metrics.json", {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "completed_steps": completed, "error": type(error).__name__, "message": str(error),
                "last_logged": _json_row(history[-1]) if history else None,
            })
            raise
        return history
