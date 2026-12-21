"""Chebyshev encoding, element-wise identical to upstream CAFE's encoder.

Upstream builds the basis per coordinate dimension and concatenates by
dimension, so a 2-D input yields [T0(y)..T_{J-1}(y), T0(x)..T_{J-1}(x)].
That order matters: a stage-major layout is indistinguishable from this one
when D == 1 and wrong when D == 2, which is why tests pin it.
"""

import torch
from torch import Tensor, nn


class ChebyshevEncoder(nn.Module):
    """T_0..T_{order-1} of every coordinate, concatenated per dimension."""

    def __init__(self, input_dim: int, order: int, *, clamp: bool = False):
        super().__init__()
        if input_dim < 1 or order < 1:
            raise ValueError("input_dim and order must be >= 1")
        self.input_dim = input_dim
        self.order = order
        self.out_features = input_dim * order
        # Upstream extrapolates instead of clamping; T_n grows fast outside
        # [-1, 1], so clamping stays available but off by default.
        self.clamp = clamp

    def forward(self, coords: Tensor) -> Tensor:
        if coords.ndim != 2 or coords.shape[1] != self.input_dim:
            raise ValueError(f"Expected [N,{self.input_dim}] coordinates")
        x = coords.clamp(-1.0, 1.0) if self.clamp else coords
        columns = []
        for dim in range(self.input_dim):
            column = x[:, dim]
            basis = [torch.ones_like(column)]
            if self.order > 1:
                basis.append(column)
            for _ in range(2, self.order):
                basis.append(2 * column * basis[-1] - basis[-2])
            columns.append(torch.stack(basis, dim=-1))
        return torch.cat(columns, dim=-1)
