"""Differentiable full-spectrum objectives on regularly sampled inputs."""

import torch
from torch import Tensor, nn


FFT_DIMS = {"signal": (-1,), "image": (-2, -1)}


class FFTLoss(nn.Module):
    """Match residual spectral energy on [B,C,N] or [B,C,H,W] tensors."""

    def __init__(self, input_layout: str, *, weight: Tensor | None = None,
                 mix: float = 1.0):
        super().__init__()
        if not isinstance(input_layout, str) or input_layout not in FFT_DIMS:
            raise ValueError("FFT input_layout must be 'signal' or 'image'")
        if type(mix) not in (float, int) or not 0 <= mix <= 1:
            raise ValueError("FFT mix must be in [0,1]")
        self.input_layout = input_layout
        self.fft_dims = FFT_DIMS[input_layout]
        self.mix = mix

        if weight is not None:
            if (not isinstance(weight, Tensor) or weight.ndim != len(self.fft_dims)
                    or weight.numel() == 0 or not weight.is_floating_point()):
                raise ValueError("FFT weight must be a nonempty floating tensor on the frequency grid")
            weight = weight.detach().to(torch.float64)
            maximum = weight.max()
            if not torch.isfinite(weight).all() or (weight < 0).any() or maximum <= 0:
                raise ValueError("FFT weight must be finite, nonnegative and have a positive entry")
            # Rescale before averaging to avoid overflow with very large raw weights.
            weight = weight / maximum
            weight = weight / weight.mean()
        self.register_buffer("weight", weight)

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        if prediction.shape != target.shape:
            raise ValueError("FFT prediction and target must have identical shapes")
        if prediction.device != target.device or prediction.dtype != target.dtype:
            raise ValueError("FFT prediction and target must match in device and dtype")
        if prediction.dtype not in (torch.float32, torch.float64):
            raise ValueError("FFT loss expects float32 or float64 inputs")
        if prediction.ndim != len(self.fft_dims) + 2 or prediction.numel() == 0:
            raise ValueError(f"Expected a nonempty FFT {self.input_layout} layout")
        if self.weight is not None and self.weight.shape != prediction.shape[2:]:
            raise ValueError("FFT weight shape must match the complete frequency grid")

        residual = prediction - target
        if self.mix == 0:
            return residual.square().mean()

        spectrum = torch.fft.fftn(residual, dim=self.fft_dims, norm="ortho")
        energy = spectrum.real.square() + spectrum.imag.square()
        if self.weight is not None:
            energy = energy * self.weight.to(energy)
        frequency_loss = energy.mean()
        if self.mix == 1:
            return frequency_loss
        return (1 - self.mix) * residual.square().mean() + self.mix * frequency_loss
