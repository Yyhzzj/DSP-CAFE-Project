"""Objective construction and the sole flat-to-loss layout boundary."""

from torch import Tensor, nn

from datasets import restore_image
from losses.fft_loss import FFT_DIMS, FFTLoss


def validate_loss(name: str, params: dict) -> None:
    if name == "mse":
        if params != {}:
            raise ValueError("mse requires empty params and mean reduction")
        return
    if name == "fft":
        if not isinstance(params, dict) or set(params) != {"input_layout"}:
            raise ValueError("fft requires exactly loss.params.input_layout")
        layout = params["input_layout"]
        if not isinstance(layout, str) or layout not in FFT_DIMS:
            raise ValueError("FFT input_layout must be 'signal' or 'image'")
        return
    raise ValueError(f"Unregistered loss: {name!r}")


def build_loss(name: str, params: dict) -> nn.Module:
    validate_loss(name, params)
    if name == "fft":
        return FFTLoss(**params)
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
