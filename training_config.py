"""Validation and runtime setup for smoke runs. No environment changes on import."""

import math
import random
import re
from pathlib import Path

import numpy as np
import torch
import yaml

from losses import validate_loss
from metrics import BASE_METRICS
from models import validate_model_params
from pilot_data import validate_pilot
from signal_data import SIGNAL_SPECS


def _keys(section: dict, name: str, fields: str, *, optional: tuple[str, ...] = ()) -> None:
    expected = set(fields.split())
    if not isinstance(section, dict) or set(section).difference(optional) != expected:
        extra = f" (optional: {', '.join(optional)})" if optional else ""
        raise ValueError(f"{name} requires exactly these fields: {fields}{extra}")


def _positive(value: object, key: str, *, integer: bool = False) -> None:
    if (type(value) not in ((int,) if integer else (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"Invalid {key}: {value!r}")


def _validate_frequency(frequency: dict, upper: float) -> None:
    """Validate the complete opt-in block without constructing a grid or running FFT."""
    _keys(frequency, "evaluation.frequency", "boundaries relative_energy_tol")
    edges = frequency["boundaries"]
    if (not isinstance(edges, list) or len(edges) != 2
            or any(type(v) not in (int, float) for v in edges)
            or not 0 < edges[0] < edges[1] < upper):
        raise ValueError(f"evaluation.frequency.boundaries must satisfy 0 < b1 < b2 < {upper}")
    tol = frequency["relative_energy_tol"]
    if type(tol) not in (int, float) or not 0 <= tol < 1:
        raise ValueError("evaluation.frequency.relative_energy_tol must be in [0,1)")


def validate_config(cfg: dict) -> None:
    """Reject ambiguous, unsupported or incomplete runs before creating output."""
    _keys(cfg, "config", "experiment data model training loss evaluation output device")
    exp, model, data, train = (cfg[k] for k in ("experiment", "model", "data", "training"))
    _keys(exp, "experiment", "kind experiment_name seed task_type")
    _keys(model, "model", "name input_dim output_dim params")
    validate_model_params(model["name"], model["params"])
    _keys(cfg["loss"], "loss", "name params")
    evaluation = cfg["evaluation"]
    _keys(evaluation, "evaluation", "metrics reference_peak", optional=("frequency",))
    metrics = evaluation["metrics"]
    if not isinstance(metrics, list) or any(m not in BASE_METRICS for m in metrics):
        raise ValueError(f"Unregistered metric in {metrics!r}")
    if len(metrics) != len(BASE_METRICS) or set(metrics) != set(BASE_METRICS):
        raise ValueError("Both mse and psnr are required exactly once")
    output = cfg["output"]
    _keys(output, "output", "root save_checkpoint save_images")
    if not isinstance(output["root"], str) or not output["root"].strip():
        raise ValueError("Missing output.root")
    if any(type(output[k]) is not bool for k in ("save_checkpoint", "save_images")):
        raise ValueError("Output switches must be boolean")
    _keys(train, "training", "num_steps learning_rate optimizer weight_decay scheduler grad_clip log_interval",
          optional=("eta_min",))
    _keys(cfg["device"], "device", "device")
    if exp["kind"] not in ("smoke", "pilot") or exp["task_type"] not in ("image", "signal"):
        raise ValueError("Expected kind=smoke or pilot and task_type=image or signal")
    name = exp["experiment_name"]
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name):
        raise ValueError("Use letters, digits, underscores or hyphens for experiment_name")
    if not isinstance(data, dict) or not isinstance(data.get("data_id"), str) or not re.fullmatch(
        r"[\w-]+", data["data_id"]
    ):
        raise ValueError("data_id requires letters, digits, underscores or hyphens")
    if type(exp["seed"]) is not int or not 0 <= exp["seed"] < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    image = exp["task_type"] == "image"
    for field in ("input_dim", "output_dim"):
        _positive(model[field], field, integer=True)
    if (model["input_dim"], model["output_dim"]) != ((2, 3) if image else (1, 1)):
        raise ValueError("Model dimensions disagree with task_type")
    peak = evaluation["reference_peak"]
    if image and peak is not None:
        raise ValueError("Image PSNR uses a fixed unit peak. Set reference_peak to null")
    if peak is not None:
        _positive(peak, "reference_peak")
    if image:
        _keys(data, "data", "data_id data_path grid_shape normalize")
        shape = data["grid_shape"]
        if not isinstance(shape, list) or len(shape) != 2:
            raise ValueError("grid_shape requires [H,W]")
        for length in shape:
            _positive(length, "grid_shape", integer=True)
        if type(data["normalize"]) is not bool:
            raise ValueError("normalize must be boolean")
        path = data["data_path"]
        if path is not None and (not isinstance(path, str) or not Path(path).is_file()):
            raise ValueError("data_path must be an existing test image or null")
    else:
        _keys(data, "data", "data_id n sample_rate_hz")
        _positive(data["n"], "n", integer=True)
        _positive(data["sample_rate_hz"], "sample_rate_hz")
    if evaluation.get("frequency") is not None:
        _validate_frequency(evaluation["frequency"], 1.0 if image else data["sample_rate_hz"] / 2)
    validate_loss(**cfg["loss"], task_type=exp["task_type"], data=data, evaluation=evaluation)
    for field in ("num_steps", "log_interval"):
        _positive(train[field], field, integer=True)
    _positive(train["learning_rate"], "learning_rate")
    if "eta_min" in train:
        floor = train["eta_min"]
        if (train["scheduler"] != "cosine" or type(floor) not in (int, float)
                or not 0 <= floor <= train["learning_rate"]):
            raise ValueError("eta_min requires cosine and 0 <= eta_min <= learning_rate")
    if train["grad_clip"] is not None:
        _positive(train["grad_clip"], "grad_clip")
    decay = train["weight_decay"]
    if type(decay) not in (int, float) or not math.isfinite(decay) or decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if train["optimizer"] not in ("adam", "sgd") or train["scheduler"] not in (None, "cosine"):
        raise ValueError("Expected adam/sgd and cosine/null")
    if cfg["device"]["device"] not in ("cpu", "cuda", "auto"):
        raise ValueError("device must be cpu, cuda or auto")
    if exp["kind"] == "pilot":
        validate_pilot(cfg)
    elif data["data_id"].startswith("p1_") or data["data_id"] in SIGNAL_SPECS:
        raise ValueError("Pilot inputs require kind=pilot")


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    validate_config(cfg)
    return cfg


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in this PyTorch runtime")
    if requested not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device: {requested}")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    # manual_seed covers CPU and all CUDA generators without probing devices on CPU runs.
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
