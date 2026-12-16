"""Image layouts and sampling coordinates for CAFE. See docs/interface_spec.md."""

from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms.functional import pil_to_tensor

Device = str | torch.device
GridShape = tuple[int, int]
Size = GridShape | list[int]


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _shape(size: Size) -> GridShape:
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError("Expected a (height, width) pair")
    return _positive_int(size[0], "height"), _positive_int(size[1], "width")


def load_image(
    path: str | Path,
    *,
    size: Size | None = None,
    normalize: bool = True,
    device: Device = "cpu",
) -> tuple[Tensor, GridShape]:
    """Read RGB float32 [3,H,W] and return the actual (H,W) after optional resizing.

    Drop alpha and replicate grayscale. Values are in [-1,1] by default or
    [0,1] when normalize=False. Only an explicit size requests a resize.
    """
    path = Path(path)
    if path.suffix.lower() == ".mat":
        raise ValueError("MAT files are not supported")
    target = _shape(size) if size is not None else None
    with Image.open(path) as source:
        rgb = source.convert("RGB")
        if target is not None:
            height, width = target
            rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
        image = pil_to_tensor(rgb).to(device=device, dtype=torch.float32)
    image.div_(255)
    if normalize:
        image.mul_(2).sub_(1)
    return image, (rgb.height, rgb.width)


def _axis(length: int, device: Device) -> Tensor:
    # linspace includes both endpoints, or just the start for a singleton.
    return torch.linspace(-1, 1, steps=length, dtype=torch.float32, device=device)


def make_1d_coordinates(
    n: int,
    sample_rate_hz: float,
    *,
    t0_s: float = 0.0,
    device: Device = "cpu",
) -> tuple[Tensor, Tensor]:
    """Return [N,1] model coordinates (float32) and physical seconds (float64).

    sample_rate_hz is samples per second. At N=1 the only pair is (-1, t0_s).
    """
    n = _positive_int(n, "n")
    for name, value in (("sample_rate_hz", sample_rate_hz), ("t0_s", t0_s)):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    time_s = torch.arange(n, dtype=torch.float64, device=device)
    time_s.div_(float(sample_rate_hz)).add_(float(t0_s))
    return _axis(n, device).unsqueeze(1), time_s.unsqueeze(1)


def make_2d_grid(grid_shape: Size, *, device: Device = "cpu") -> Tensor:
    """Return float32 [H*W,2] in (y,x) order, with x varying fastest."""
    height, width = _shape(grid_shape)
    y = _axis(height, device)
    x = y if height == width else _axis(width, device)
    return torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1).reshape(-1, 2)


def flatten_image(image: Tensor) -> tuple[Tensor, GridShape]:
    """Map [C,H,W] to [H*W,C] and (H,W), preserving dtype, device and gradients."""
    if not isinstance(image, Tensor):
        raise TypeError("image must be a Tensor")
    if image.ndim != 3 or image.numel() == 0:
        raise ValueError("Expected a nonempty [C,H,W] image")
    channels, height, width = image.shape
    pixels = image.permute(1, 2, 0).reshape(height * width, channels)
    return pixels, (height, width)


def restore_image(pixels: Tensor, grid_shape: Size) -> Tensor:
    """Restore ordered [H*W,C] pixels to [C,H,W] without clipping or rescaling."""
    height, width = _shape(grid_shape)
    if not isinstance(pixels, Tensor):
        raise TypeError("pixels must be a Tensor")
    if pixels.ndim != 2 or pixels.shape[1] == 0 or pixels.shape[0] != height * width:
        raise ValueError(f"Expected [{height * width},C] pixels with C >= 1 for {(height, width)}")
    return pixels.reshape(height, width, -1).permute(2, 0, 1)
