"""Validation and runtime setup for smoke runs. No environment changes on import."""

import math
import random
import re
from pathlib import Path

import numpy as np
import torch
import yaml


def _keys(section: dict, name: str, fields: str) -> None:
    expected = set(fields.split())
    if not isinstance(section, dict) or set(section) != expected:
        raise ValueError(f"{name} requires exactly these fields: {fields}")


def _positive(value: object, key: str, *, integer: bool = False) -> None:
    if (type(value) not in ((int,) if integer else (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"Invalid {key}: {value!r}")


def validate_config(cfg: dict) -> None:
    """Reject ambiguous, unsupported or incomplete runs before creating output."""
    _keys(cfg, "config", "experiment model data training device")
    exp, model, data, train = (cfg[k] for k in ("experiment", "model", "data", "training"))
    _keys(exp, "experiment", "kind experiment_name seed output_dir task_type")
    fields = "name input_dim output_dim hidden_features"
    official = isinstance(model, dict) and model.get("name") == "official_cafe_net"
    if official:
        fields += " rff_mapping_size rff_scale cheb_order num_branches hidden_layers"
    _keys(model, "model", fields)
    if official:
        for key in ("rff_mapping_size", "cheb_order", "num_branches", "hidden_layers"):
            _positive(model[key], key, integer=True)
        _positive(model["rff_scale"], "rff_scale")
    _keys(train, "training", "num_steps learning_rate optimizer weight_decay scheduler grad_clip log_interval")
    _keys(cfg["device"], "device", "device")
    if exp["kind"] != "smoke" or exp["task_type"] not in ("image", "signal"):
        raise ValueError("Expected kind=smoke and task_type=image or signal")
    name = exp["experiment_name"]
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name):
        raise ValueError("Use letters, digits, underscores or hyphens for experiment_name")
    if not isinstance(exp["output_dir"], str) or not exp["output_dir"].strip():
        raise ValueError("Missing output_dir")
    if type(exp["seed"]) is not int or not 0 <= exp["seed"] < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    image = exp["task_type"] == "image"
    for field in ("input_dim", "output_dim", "hidden_features"):
        _positive(model[field], field, integer=True)
    if (model["input_dim"], model["output_dim"]) != ((2, 3) if image else (1, 1)):
        raise ValueError("Model dimensions disagree with task_type")
    if model["name"] not in ("tiny_mlp", "official_cafe_net"):
        raise ValueError("Unknown smoke model")
    if image:
        _keys(data, "data", "data_path grid_shape normalize")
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
        fields = "n sample_rate_hz"
        if isinstance(data, dict) and "reference_peak" in data:
            fields += " reference_peak"
            if data["reference_peak"] is not None:
                _positive(data["reference_peak"], "reference_peak")
        _keys(data, "data", fields)
        _positive(data["n"], "n", integer=True)
        _positive(data["sample_rate_hz"], "sample_rate_hz")
    for field in ("num_steps", "log_interval"):
        _positive(train[field], field, integer=True)
    _positive(train["learning_rate"], "learning_rate")
    if train["grad_clip"] is not None:
        _positive(train["grad_clip"], "grad_clip")
    decay = train["weight_decay"]
    if type(decay) not in (int, float) or not math.isfinite(decay) or decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if train["optimizer"] not in ("adam", "sgd") or train["scheduler"] not in (None, "cosine"):
        raise ValueError("Expected adam/sgd and cosine/null")
    if cfg["device"]["device"] not in ("cpu", "cuda", "auto"):
        raise ValueError("device must be cpu, cuda or auto")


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
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
