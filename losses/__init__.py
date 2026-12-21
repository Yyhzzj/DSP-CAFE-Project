"""Objective construction and the sole flat-to-loss layout boundary."""

from sys import float_info

import torch
from torch import Tensor, nn

from datasets import restore_image
from losses.fft_loss import FFT_DIMS, FFTLoss
from metrics.frequency_metrics import BANDS, make_1d_frequency_masks, make_2d_frequency_masks


def _weighted_loss_params(params: dict, *, task_type: str | None,
                          data: dict | None, evaluation: dict | None) -> tuple:
    """Validate a weighted configuration without allocating a frequency grid."""
    if not isinstance(params, dict) or set(params) != {"band_weights", "mix"}:
        raise ValueError("fft_weighted requires exactly loss.params.band_weights and mix")
    weights = params["band_weights"]
    if not isinstance(weights, dict) or set(weights) != set(BANDS):
        raise ValueError("band_weights must contain exactly low, mid and high")
    if (any(type(weight) not in (int, float) or not 0 <= weight <= float_info.max
            for weight in weights.values()) or not any(weights.values())):
        raise ValueError("band_weights must be finite, nonnegative and not all zero")
    mix = params["mix"]
    if type(mix) not in (int, float) or not 0 <= mix <= 1:
        raise ValueError("mix must be a real number in [0,1]")

    if task_type not in ("signal", "image") or not isinstance(data, dict):
        raise ValueError("fft_weighted requires experiment.task_type and data")
    if task_type == "signal":
        n = data.get("n")
        sample_rate_hz = data.get("sample_rate_hz")
        if type(n) is not int or n <= 0:
            raise ValueError("data.n must be a positive integer")
        if (type(sample_rate_hz) not in (int, float)
                or not 0 < sample_rate_hz <= float_info.max):
            raise ValueError("data.sample_rate_hz must be a finite positive number")
        limit = sample_rate_hz / 2
    else:
        shape = data.get("grid_shape")
        if (not isinstance(shape, (list, tuple)) or len(shape) != 2
                or any(type(size) is not int or size <= 0 for size in shape)):
            raise ValueError("data.grid_shape must contain positive H and W")
        limit = 1.0

    frequency = evaluation.get("frequency") if isinstance(evaluation, dict) else None
    if not isinstance(frequency, dict) or set(frequency) != {"boundaries", "relative_energy_tol"}:
        raise ValueError("fft_weighted requires evaluation.frequency with boundaries and relative_energy_tol")
    boundaries = frequency["boundaries"]
    if (not isinstance(boundaries, (list, tuple)) or len(boundaries) != 2
            or any(type(edge) not in (int, float) for edge in boundaries)
            or not 0 < boundaries[0] < boundaries[1] < limit):
        raise ValueError(f"evaluation.frequency.boundaries must satisfy 0 < b1 < b2 < {limit}")
    tol = frequency["relative_energy_tol"]
    if type(tol) not in (int, float) or not 0 <= tol < 1:
        raise ValueError("evaluation.frequency.relative_energy_tol must be in [0,1)")
    return weights, mix, tuple(boundaries)


def validate_loss(name: str, params: dict, *, task_type: str | None = None,
                  data: dict | None = None, evaluation: dict | None = None) -> None:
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
        if task_type is not None and layout != task_type:
            raise ValueError("FFT input_layout must match experiment.task_type")
        return
    if name == "fft_weighted":
        _weighted_loss_params(params, task_type=task_type, data=data, evaluation=evaluation)
        return
    raise ValueError(f"Unregistered loss: {name!r}")


def build_loss(name: str, params: dict, *, task_type: str | None = None,
               data: dict | None = None, evaluation: dict | None = None) -> nn.Module:
    if name == "fft_weighted":
        weights, mix, boundaries = _weighted_loss_params(
            params, task_type=task_type, data=data, evaluation=evaluation,
        )
        if task_type == "signal":
            _, masks = make_1d_frequency_masks(
                data["n"], data["sample_rate_hz"], boundaries_hz=boundaries,
            )
        else:
            _, masks = make_2d_frequency_masks(data["grid_shape"], boundaries=boundaries)
        weight = sum(masks[band].to(torch.float64) * float(weights[band]) for band in BANDS)
        return FFTLoss(task_type, weight=weight, mix=mix)

    validate_loss(name, params, task_type=task_type, data=data, evaluation=evaluation)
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
