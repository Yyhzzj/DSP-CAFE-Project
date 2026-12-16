"""Objective construction and the sole flat-to-loss layout boundary."""

from torch import Tensor, nn

from datasets import restore_image


def validate_loss(name: str, params: dict) -> None:
    if name != "mse":
        raise ValueError(f"Unregistered loss: {name!r}")
    if params != {}:
        raise ValueError("mse requires empty params and mean reduction")


def build_loss(name: str, params: dict) -> nn.Module:
    validate_loss(name, params)
    return nn.MSELoss()


def loss_inputs(prediction: Tensor, target: Tensor, *, layout: str,
                grid_shape: tuple[int, int] | None = None) -> tuple[Tensor, Tensor]:
    """Adapt both tensors identically, preserving autograd. No FFT is applied."""
    if layout == "flat":
        return prediction, target
    if layout == "signal" and grid_shape is None:
        return prediction.T.unsqueeze(0), target.T.unsqueeze(0)
    if layout == "image" and grid_shape is not None:
        return (restore_image(prediction, grid_shape).unsqueeze(0),
                restore_image(target, grid_shape).unsqueeze(0))
    raise ValueError("Incompatible loss layout and grid_shape")
