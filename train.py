"""Command-line entry for full-grid smoke and pilot runs."""

import argparse
from copy import deepcopy

import torch
from torch import Tensor

from datasets import flatten_image, load_image, make_1d_coordinates, make_2d_grid
from losses import build_loss
from models import build_model
from signal_data import SIGNAL_SPECS, make_1d_signal
from trainer import Trainer
from training_config import load_config, resolve_device, seed_everything, validate_config


def smoke_data(cfg: dict, device: torch.device) -> tuple[Tensor, Tensor]:
    """Build a complete ordered grid. Synthetic inputs require no external files."""
    data = cfg["data"]
    data_id = data["data_id"]
    if data_id.startswith("e5_"):
        raise ValueError(
            f"data_id={data_id!r} requires the E5 data recipe. Replay the run with "
            'python -B -m experiments.E_frequency_analysis.smoke_frequency_trainer --replay "RUN_DIRECTORY"'
        )

    if cfg["experiment"]["task_type"] == "signal":
        if data_id in SIGNAL_SPECS:
            return make_1d_signal(**data, device=device)
        if cfg["experiment"]["kind"] == "pilot" or data_id.startswith("signal_"):
            raise ValueError("Unregistered signal; no smoke fallback")
        coords, time_s = make_1d_coordinates(data["n"], data["sample_rate_hz"], device=device)
        return coords, torch.sin(2 * torch.pi * time_s).float()

    shape = data["grid_shape"]
    coords = make_2d_grid(shape, device=device)
    if data["data_path"] is not None:
        image, _ = load_image(data["data_path"], size=shape,
                              normalize=data["normalize"], device=device)
        target, _ = flatten_image(image)
    else:
        y, x = coords.unbind(dim=1)
        target = torch.stack((y, x, x * y), dim=1)
        if not data["normalize"]:
            target = target / 2 + 0.5
    return coords, target


def prepare(cfg: dict, *, formal_job: str | None = None) -> tuple[Trainer, Tensor, Tensor]:
    """Set seeds before constructing either the data or the model."""
    cfg = deepcopy(cfg)
    if formal_job is not None:
        from scripts.formal_gate import validate_attempt
        validate_attempt(cfg, formal_job)
    else:
        validate_config(cfg)
    device = resolve_device(cfg["device"]["device"])
    seed_everything(cfg["experiment"]["seed"])
    coords, target = smoke_data(cfg, device)
    spec = cfg["model"]
    model = build_model(spec["name"], spec["params"], spec["input_dim"], spec["output_dim"])
    model = model.to(device)
    criterion = build_loss(
        **cfg["loss"], task_type=cfg["experiment"]["task_type"],
        data=cfg["data"], evaluation=cfg["evaluation"],
    ).to(device)
    training = cfg["training"]
    optimizer_cls = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[training["optimizer"]]
    optimizer = optimizer_cls(model.parameters(), lr=training["learning_rate"],
                              weight_decay=training["weight_decay"])
    scheduler = None
    if training["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=training["num_steps"], eta_min=training.get("eta_min", 0.0)
        )
    trainer = Trainer(model, optimizer, criterion, cfg, scheduler)
    trainer.formal_job = formal_job
    return trainer, coords, target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.device:
        cfg["device"]["device"] = args.device
    if args.output_dir:
        cfg["output"]["root"] = args.output_dir
    trainer, coords, target = prepare(cfg)
    history = trainer.fit(coords, target)
    print(f"device={coords.device} output={trainer.output_dir}")
    print(history[-1])


if __name__ == "__main__":
    main()
