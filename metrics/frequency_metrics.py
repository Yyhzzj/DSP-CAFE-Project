
"""Frequency-domain evaluation for 1D signals and 2D RGB images.

Full complex FFT with orthonormal normalization.
Frequency masks follow the unshifted FFT ordering.
"""

import math

import torch
from torch import Tensor


BANDS = ("low", "mid", "high")

def _finite_real(value, name):
    """Accept finite native real numbers only.

    Reject booleans, numeric strings, tensors,
    and other implicitly convertible objects.
    """

    if type(value) not in (int, float):
        raise ValueError(
            f"{name} must be a real number"
        )

    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(
            f"{name} must be finite"
        ) from exc

    if not math.isfinite(result):
        raise ValueError(
            f"{name} must be finite"
        )

    return result

def _validate_boundaries(boundaries, upper_limit):
    """Validate two ordered finite frequency boundaries."""

    if (
        not isinstance(boundaries, (tuple, list))
        or len(boundaries) != 2
    ):
        raise ValueError(
            "Exactly two band boundaries are required"
        )

    low = _finite_real(
        boundaries[0],
        "low boundary",
    )

    high = _finite_real(
        boundaries[1],
        "high boundary",
    )

    if not (
        0 < low < high < upper_limit
    ):
        raise ValueError(
            "Expected 0 < low < high < upper_limit"
        )

    return low, high


def _make_masks(frequency_radius, boundaries):
    """Partition a frequency grid into three disjoint bands.

    Points within a small float64 roundoff tolerance
    below a boundary are assigned to the upper band.

    The effective thresholds remain ordered, ensuring
    that masks are disjoint and exhaustive.
    """

    low, high = boundaries

    eps = torch.finfo(frequency_radius.dtype).eps
    tolerance_factor = 8.0 * eps

    below_low = (
        frequency_radius
        < low * (1.0 - tolerance_factor)
    )

    below_high = (
        frequency_radius
        < high * (1.0 - tolerance_factor)
    )

    return {
        "low": below_low,
        "mid": (~below_low) & below_high,
        "high": ~below_high,
    }


def make_1d_frequency_masks(
    n: int,
    sample_rate_hz: float,
    *,
    boundaries_hz: tuple[float, float],
    device="cpu",
):
    """Build 1D full-spectrum masks in physical Hz.

    Frequency coordinates and masks are constructed
    on CPU in float64 for consistent boundary handling,
    then transferred to the requested device.

    Returns:
        frequencies: [N], signed frequency coordinates.
        masks: three boolean tensors of shape [N].
    """

    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer")

    fs = _finite_real(
        sample_rate_hz,
        "sample_rate_hz",
    )

    if fs <= 0:
        raise ValueError(
            "sample_rate_hz must be positive"
        )

    boundaries = _validate_boundaries(
        boundaries_hz,
        fs / 2,
    )

    frequencies = torch.fft.fftfreq(
        n,
        d=1.0 / fs,
        dtype=torch.float64,
        device="cpu",
    )

    masks = _make_masks(
        frequencies.abs(),
        boundaries,
    )

    return (
        frequencies.to(device=device),
        {
            band: mask.to(device=device)
            for band, mask in masks.items()
        },
    )


def make_2d_frequency_masks(
    grid_shape: tuple[int, int],
    *,
    boundaries: tuple[float, float],
    device="cpu",
):
    """Build radial masks in normalized 2D frequency space.

    Spatial frequencies use cycles/pixel.
    The radial denominator is sqrt(0.5^2 + 0.5^2).

    Frequency coordinates and masks are constructed
    on CPU in float64, then transferred to the
    requested device.

    Returns:
        radius: [H,W], normalized radial frequencies.
        masks: three boolean tensors of shape [H,W].
    """

    if (
        not isinstance(grid_shape, (tuple, list))
        or len(grid_shape) != 2
    ):
        raise ValueError("Expected grid_shape=(H,W)")

    h, w = grid_shape

    if any(
        not isinstance(v, int)
        or isinstance(v, bool)
        or v < 1
        for v in (h, w)
    ):
        raise ValueError(
            "H and W must be positive integers"
        )

    boundaries = _validate_boundaries(
        boundaries,
        1.0,
    )

    fy = torch.fft.fftfreq(
        h,
        d=1.0,
        dtype=torch.float64,
        device="cpu",
    )

    fx = torch.fft.fftfreq(
        w,
        d=1.0,
        dtype=torch.float64,
        device="cpu",
    )

    yy, xx = torch.meshgrid(
        fy,
        fx,
        indexing="ij",
    )

    radial_frequency = torch.sqrt(
        xx.square() + yy.square()
    )

    radius = (
        radial_frequency / math.sqrt(0.5)
    )

    masks = _make_masks(
        radius,
        boundaries,
    )

    return (
        radius.to(device=device),
        {
            band: mask.to(device=device)
            for band, mask in masks.items()
        },
    )


def _validate_inputs(prediction, target):
    """Validate evaluation tensors."""

    if not isinstance(prediction, Tensor):
        raise TypeError("prediction must be a Tensor")

    if not isinstance(target, Tensor):
        raise TypeError("target must be a Tensor")

    if prediction.shape != target.shape:
        raise ValueError("Prediction and target shape mismatch")

    if prediction.device != target.device:
        raise ValueError("Prediction and target device mismatch")

    if prediction.dtype != target.dtype:
        raise ValueError("Prediction and target dtype mismatch")

    if target.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected float32 or float64 tensors")

    if target.ndim != 2 or target.numel() == 0:
        raise ValueError("Expected nonempty flat [N,C] tensors")

    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Non-finite prediction")

    if not torch.isfinite(target).all():
        raise FloatingPointError("Non-finite target")


@torch.no_grad()
def compute_frequency_metrics(
    prediction: Tensor,
    target: Tensor,
    *,
    task_type: str,
    sample_rate_hz: float | None = None,
    grid_shape: tuple[int, int] | None = None,
    normalize: bool = False,
    boundaries: tuple[float, float],
    relative_energy_tol: float = 1e-12,
) -> dict:
    """Calculate band-wise frequency reconstruction errors.

    Input:
        1D signal: [N,1], physical amplitude scale.
        RGB image: [H*W,3], row-major pixel ordering.

    The boundaries are explicitly supplied:
        signal: physical Hz.
        image: normalized radial frequency.

    None is used for undefined metrics.
    """

    _validate_inputs(prediction, target)

    if (
        not isinstance(task_type, str)
        or task_type not in ("signal", "image")
    ):
        raise ValueError(
            "task_type must be 'signal' or 'image'"
        )

    if type(normalize) is not bool:
        raise ValueError(
            "normalize must be boolean"
        )

    relative_energy_tol = _finite_real(
        relative_energy_tol,
        "relative_energy_tol",
    )

    if not 0 <= relative_energy_tol < 1:
        raise ValueError(
            "relative_energy_tol must be in [0,1)"
        )

    # 1. Match the shared evaluation amplitude scale.
    if task_type == "signal":

        if target.shape[1] != 1:
            raise ValueError("Expected signal shape [N,1]")

        if sample_rate_hz is None:
            raise ValueError("sample_rate_hz is required")

        if normalize:
            raise ValueError(
                "Signal evaluation must use physical amplitudes"
            )

        _, masks = make_1d_frequency_masks(
            target.shape[0],
            sample_rate_hz,
            boundaries_hz=boundaries,
            device=target.device,
        )

        pred_eval = prediction.to(torch.float64).T
        target_eval = target.to(torch.float64).T

        fft_dims = (-1,)

    elif task_type == "image":

        if grid_shape is None:
            raise ValueError("grid_shape is required")

        _, masks = make_2d_frequency_masks(
            grid_shape,
            boundaries=boundaries,
            device=target.device,
        )

        h, w = grid_shape

        if target.shape != (h * w, 3):
            raise ValueError(
                "Expected RGB shape [H*W,3]"
            )

        target_lower = -1.0 if normalize else 0.0

        if not (
            (target >= target_lower)
            & (target <= 1.0)
        ).all():
            raise ValueError(
                "Image target outside configured range"
            )

        if normalize:
            prediction = prediction / 2 + 0.5
            target = target / 2 + 0.5

        pred_eval = (
            prediction.to(torch.float64)
            .reshape(h, w, 3)
            .permute(2, 0, 1)
        )

        target_eval = (
            target.to(torch.float64)
            .reshape(h, w, 3)
            .permute(2, 0, 1)
        )

        fft_dims = (-2, -1)

    else:
        raise ValueError(
            "task_type must be 'signal' or 'image'"
        )

    # 2. Calculate residual and target spectra.
    residual = pred_eval - target_eval

    error_spectrum = torch.fft.fftn(
        residual,
        dim=fft_dims,
        norm="ortho",
    )

    target_spectrum = torch.fft.fftn(
        target_eval,
        dim=fft_dims,
        norm="ortho",
    )

    error_energy = error_spectrum.abs().square()
    target_energy = target_spectrum.abs().square()

    total_error = error_energy.sum().item()
    total_target = target_energy.sum().item()

    time_mse = residual.square().mean().item()
    frequency_mse = error_energy.mean().item()

    if not all(
        math.isfinite(v)
        for v in (
            total_error,
            total_target,
            time_mse,
            frequency_mse,
        )
    ):
        raise FloatingPointError(
            "Non-finite frequency evaluation result"
        )

    # 3. Verify that masks partition the entire frequency grid.
    coverage = sum(
        masks[band].to(torch.int32)
        for band in BANDS
    )

    if not (coverage == 1).all():
        raise RuntimeError(
            "Frequency masks must be disjoint and exhaustive"
        )

    total_count = error_energy.numel()

    result = {
        "frequency_mse": frequency_mse,
        "frequency_time_mse": time_mse,
        "parseval_error": abs(
            time_mse - frequency_mse
        ),
    }

    # 4. Calculate the metrics for every frequency band.
    for band in BANDS:

        mask = masks[band]

        bin_count = int(mask.sum().item())

        # Channel-first representation:
        # signal [C,N], image [C,H,W].
        band_error = error_energy[:, mask]
        band_target = target_energy[:, mask]

        band_error_sum = band_error.sum().item()
        band_target_sum = band_target.sum().item()

        result[f"{band}_bin_count"] = bin_count

        # A. Mean squared error within the band.
        result[f"{band}_freq_error"] = (
            band_error_sum / band_error.numel()
            if band_error.numel() > 0
            else None
        )

        # B. Contribution of this band to total MSE.
        result[f"{band}_mse_contribution"] = (
            band_error_sum / total_count
        )

        # C. Share of all frequency-domain error energy.
        result[f"{band}_error_share"] = (
            band_error_sum / total_error
            if total_error > 0
            else None
        )

        # D. Error energy relative to target band energy.
        threshold = relative_energy_tol * total_target

        result[f"{band}_relative_energy_error"] = (
            band_error_sum / band_target_sum
            if (
                band_target_sum > 0
                and band_target_sum > threshold
            )
            else None
        )

    # Undefined metrics may be None.
    # Numerical overflow or NaN must not be logged
    # as a valid evaluation result.
    for name, value in result.items():

        if value is not None and not math.isfinite(value):

            raise FloatingPointError(
                f"Non-finite frequency metric: {name}"
            )

    return result
