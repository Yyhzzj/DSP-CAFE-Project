"""Shared training and evaluation scales, independent of the optimizer."""

import math

import torch
from torch import Tensor, nn

from . import frequency_metrics

BASE_METRICS = ("mse", "psnr")
PENDING = ("low_freq_error", "mid_freq_error", "high_freq_error")


def validate_pair(prediction: Tensor, target: Tensor) -> None:
    if (prediction.shape != target.shape or prediction.device != target.device
            or prediction.dtype != target.dtype or target.dtype != torch.float32):
        raise ValueError("Prediction and target must match in shape, device and float32 dtype")


@torch.no_grad()
def _basic_metrics(prediction: Tensor, target: Tensor, *, task_type: str, normalize: bool,
                   reference_peak: float | None) -> dict:
    """Report both training-scale and evaluation-scale errors at the same weights."""
    validate_pair(prediction, target)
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


@torch.no_grad()
def evaluate(prediction: Tensor, target: Tensor, *, task_type: str = "image",
             normalize: bool = False, reference_peak: float | None = None,
             sample_rate_hz: float | None = None, grid_shape: tuple[int, int] | list[int] | None = None,
             frequency: dict | None = None) -> dict:
    """Evaluate one ordered grid. Only an explicit frequency block requests FFTs."""
    result = _basic_metrics(prediction, target, task_type=task_type,
                            normalize=normalize, reference_peak=reference_peak)
    if frequency is None:
        return {**result, **dict.fromkeys(PENDING)}
    if not isinstance(frequency, dict) or set(frequency) != {"boundaries", "relative_energy_tol"}:
        raise ValueError("frequency requires boundaries and relative_energy_tol only")
    # Both evaluators receive the original tensors, including normalized RGB.
    result.update(frequency_metrics.compute_frequency_metrics(
        prediction, target, task_type=task_type, normalize=normalize,
        sample_rate_hz=sample_rate_hz, grid_shape=grid_shape, **frequency,
    ))
    return result
