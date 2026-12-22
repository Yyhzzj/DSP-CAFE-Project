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

from PIL import Image

from datasets import make_2d_grid, restore_image
from losses import loss_inputs
from metrics import evaluate, validate_pair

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


def save_images(path: Path, prediction: Tensor, target: Tensor, data: dict) -> None:
    """Visualize predictions and RGB absolute error in unit-range coordinates."""
    if data["normalize"]:
        prediction, target = prediction / 2 + 0.5, target / 2 + 0.5
    for name, pixels in (("reconstruction", prediction), ("residual", (prediction - target).abs())):
        image = restore_image(pixels, data["grid_shape"]).permute(1, 2, 0)
        rgb = image.detach().clamp(0, 1).mul(255).round().byte().cpu().numpy()
        Image.fromarray(rgb).save(path / f"{name}.png")


def _json_row(row: dict) -> dict:
    if row.get("psnr") == math.inf:
        return {**row, "psnr": None, "psnr_reason": "mse_zero"}
    return row


class Trainer:
    """Fit one ordered coordinate table. Each fit creates a separate run directory."""

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 criterion: nn.Module, config: dict,
                 scheduler: torch.optim.lr_scheduler.LRScheduler | None = None):
        self.formal_job = None
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.config = config
        self.exp = config["experiment"]
        self.task = self.exp["task_type"]
        self.data = config["data"]
        self.options = config["training"]
        self.output = config["output"]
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

    def _start_run(self, device: torch.device) -> tuple[Path, dict]:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
        model = self.config["model"]["name"]
        loss = self.config["loss"]["name"]
        kind = self.exp["kind"]
        name = (f"{stamp}_{kind}_{self.task}_{model}_{self.data['data_id']}_{loss}_"
                f"s{self.exp['seed']}_{self.exp['experiment_name']}_{uuid4().hex[:8]}")
        path = Path(self.output["root"]) / kind / name
        status = _git("status", "--porcelain")
        metadata = {
            "git_commit": _git("rev-parse", "HEAD"),
            "git_clean": status == "" if status is not None else None,
            "cafe_commit": _git("-C", "third_party/CAFE", "rev-parse", "HEAD"),
            "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in self.model.parameters()),
        }
        if self.config["evaluation"].get("frequency") is not None:
            # Record fixed conventions only. All tunable values live in config.yaml.
            metadata["frequency_convention"] = {
                "boundary_unit": "Hz" if self.task == "signal" else "normalized_radial_frequency",
                "radius": "abs(f)" if self.task == "signal" else "hypot(fy,fx)/sqrt(0.5)",
                "fft_norm": "ortho", "spectrum": "full_complex_unshifted",
                "bands": ["[0,b1)", "[b1,b2)", "[b2,+inf)"],
                "boundary_rule": "compare against b * (1 - 8 * float64_eps)",
            }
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
            "model_class": type(self.model).__name__, "criterion": type(self.criterion).__name__,
            **metadata,
            **getattr(self, "_formal_environment", {}),
        })
        return path, {
            **metadata, "run_id": name, "experiment_name": self.exp["experiment_name"],
            "task_type": self.task, "seed": self.exp["seed"], "model": model,
            "data_id": self.data["data_id"], "loss": loss, "device": str(device),
            "selection": "max_psnr" if self.task == "image" else "min_mse",
        }

    def _save(self, path: Path, row: dict) -> None:
        if not self.output["save_checkpoint"]:
            return
        state = {
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "step": row["step"], "seed": self.exp["seed"], "metrics": row,
            "model_config": self.config["model"],
        }
        temp = path.with_suffix(".pth.tmp")
        torch.save(state, temp)
        temp.replace(path)

    def _objective(self, prediction: Tensor, target: Tensor) -> Tensor:
        validate_pair(prediction, target)
        # Structured objectives declare the layout required by their transform.
        layout = getattr(self.criterion, "input_layout", "flat")
        inputs = loss_inputs(prediction, target, layout=layout, grid_shape=self.data.get("grid_shape"))
        loss = self.criterion(*inputs)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise FloatingPointError("Training loss must be a finite scalar")
        return loss

    @torch.no_grad()
    def _measure(self, coords: Tensor, target: Tensor) -> tuple[dict, Tensor]:
        self.model.eval()
        prediction = self.model(coords)
        metrics = evaluate(prediction, target, task_type=self.task,
                           normalize=self.data.get("normalize", False),
                           reference_peak=self.config["evaluation"]["reference_peak"],
                           sample_rate_hz=self.data.get("sample_rate_hz"),
                           grid_shape=self.data.get("grid_shape"),
                           frequency=self.config["evaluation"].get("frequency"))
        metrics["loss"] = self._objective(prediction, target).item()
        return metrics, prediction

    def _update(self, coords: Tensor, target: Tensor) -> None:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        prediction = self.model(coords)
        loss = self._objective(prediction, target)
        loss.backward()
        clip = self.options["grad_clip"]
        nn.utils.clip_grad_norm_(self.model.parameters(), clip if clip is not None else math.inf,
                                 error_if_nonfinite=True)
        self.optimizer.step()

    def fit(self, coords: Tensor, target: Tensor) -> list[dict]:
        """Log step zero and post-update metrics, including the final update."""
        if self.exp["kind"] == "formal" and self.formal_job:
            from scripts.formal_gate import check_runtime
            self._formal_environment = check_runtime(self, coords, target)
        elif self.exp["kind"] not in ("smoke", "pilot"):
            raise ValueError("Formal training is disabled")
        if coords.is_cuda and self.exp["kind"] in ("pilot", "formal"):
            torch.cuda.reset_peak_memory_stats(coords.device)
        path, summary = self._start_run(coords.device)
        steps = self.options["num_steps"]
        history = []
        best = None
        best_prediction = None
        completed = 0
        elapsed = 0.0

        def now() -> float:
            if coords.is_cuda:
                torch.cuda.synchronize(coords.device)
            return perf_counter()

        started = perf_counter()
        try:
            self._check_grid(coords, target)
            with (path / "metrics.csv").open("x", encoding="utf-8", newline="") as stream:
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

                    metrics, prediction = self._measure(coords, target)
                    elapsed += now() - start
                    row = dict(step=step, **metrics, learning_rate=lr, elapsed_time=elapsed)
                    history.append(row)
                    csv_row = {k: v for k, v in row.items() if k != "exact_match"}
                    if step == 0:
                        writer = csv.DictWriter(stream, fieldnames=list(csv_row))
                        writer.writeheader()
                    writer.writerow(csv_row)
                    stream.flush()
                    if best is None or (
                        row["psnr"] > best["psnr"] if self.task == "image"
                        else row["mse"] < best["mse"]
                    ):
                        self._save(path / "best_model.pth", row)
                        best = row
                        if self.task == "image" and self.output["save_images"]:
                            # Snapshot the same evaluation even when checkpoint writes are disabled.
                            best_prediction = prediction.detach().clone()
                    start = now()

            self._save(path / "last_model.pth", history[-1])
            if best_prediction is not None:
                save_images(path, best_prediction, target, self.data)
            summary.update(status="completed", final=_json_row(history[-1]))
        except (Exception, KeyboardInterrupt) as error:
            summary.update(
                status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                error=type(error).__name__, message=str(error), final=None,
                last_logged=_json_row(history[-1]) if history else None,
            )
            raise
        finally:
            if self.exp["kind"] in ("pilot", "formal"):
                summary["peak_allocated_bytes"] = (
                    torch.cuda.max_memory_allocated(coords.device) if coords.is_cuda else None)
                summary["peak_reserved_bytes"] = (
                    torch.cuda.max_memory_reserved(coords.device) if coords.is_cuda else None)
            summary.update(completed_steps=completed, elapsed_time=elapsed,
                           wall_time=perf_counter() - started, best=_json_row(best) if best else None)
            _write_json(path / "summary.json", summary)
        return history
