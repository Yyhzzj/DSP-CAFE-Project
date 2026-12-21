"""Random Fourier features with a frozen frequency matrix.

Upstream keeps the matrix in `parameters()` behind `requires_grad=False`, which
means optimizers still see it. Here it is a buffer: same `state_dict` key
(`encoder_rff.B`), so weights load across both spellings, but
`model.parameters()` no longer contains it.
"""

import torch
from torch import Tensor, nn


class RandomFourierFeatures(nn.Module):
    """[sin(2*pi*Bx), cos(2*pi*Bx)] with B ~ N(0, scale^2), frozen."""

    def __init__(self, input_dim: int, mapping_size: int, scale: float):
        super().__init__()
        if input_dim < 1 or mapping_size < 1:
            raise ValueError("input_dim and mapping_size must be >= 1")
        if not scale > 0:
            raise ValueError("scale must be positive")
        self.input_dim = input_dim
        self.mapping_size = mapping_size
        self.out_features = 2 * mapping_size
        self.register_buffer("B", torch.randn(mapping_size, input_dim) * scale)

    def forward(self, coords: Tensor) -> Tensor:
        if coords.ndim != 2 or coords.shape[1] != self.input_dim:
            raise ValueError(f"Expected [N,{self.input_dim}] coordinates")
        projection = coords @ self.B.t()
        return torch.cat([torch.sin(2 * torch.pi * projection),
                          torch.cos(2 * torch.pi * projection)], dim=-1)
