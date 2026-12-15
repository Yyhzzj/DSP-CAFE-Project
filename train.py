"""Command-line entry for full-grid smoke tests, not formal experiments."""

import argparse
from copy import deepcopy

import torch
from torch import Tensor, nn

from datasets import flatten_image, load_image, make_1d_coordinates, make_2d_grid
from trainer import Trainer
from training_config import load_config, resolve_device, seed_everything, validate_config


class TinyMLP(nn.Sequential):
    """Small regression fixture used only to exercise the trainer."""

    def __init__(self, input_dim: int, output_dim: int, hidden_features: int):
        super().__init__(nn.Linear(input_dim, hidden_features), nn.Tanh(),
                         nn.Linear(hidden_features, output_dim))


def smoke_data(cfg: dict, device: torch.device) -> tuple[Tensor, Tensor]:
    """Build a complete ordered grid. Synthetic inputs require no external files."""
    data = cfg["data"]
    if cfg["experiment"]["task_type"] == "signal":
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


def prepare(cfg: dict) -> tuple[Trainer, Tensor, Tensor]:
    """Set seeds before constructing either the data or the model."""
    cfg = deepcopy(cfg)
    validate_config(cfg)
    device = resolve_device(cfg["device"]["device"])
    seed_everything(cfg["experiment"]["seed"])
    coords, target = smoke_data(cfg, device)
    options = cfg["model"].copy()
    name = options.pop("name")
    if name == "official_cafe_net":
        from cafe_adapter import OfficialCafeAdapter

        model = OfficialCafeAdapter(**options)
    else:
        model = TinyMLP(**options)
    model = model.to(device)
    training = cfg["training"]
    optimizer_cls = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[training["optimizer"]]
    optimizer = optimizer_cls(model.parameters(), lr=training["learning_rate"],
                              weight_decay=training["weight_decay"])
    scheduler = None
    if training["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=training["num_steps"], eta_min=0.0
        )
    return Trainer(model, optimizer, nn.MSELoss(), cfg, scheduler), coords, target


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
        cfg["experiment"]["output_dir"] = args.output_dir
    trainer, coords, target = prepare(cfg)
    history = trainer.fit(coords, target)
    print(f"device={coords.device} output={trainer.output_dir}")
    print(history[-1])


if __name__ == "__main__":
    main()
