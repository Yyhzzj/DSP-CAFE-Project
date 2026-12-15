"""Smoke-only adapter for upstream CAFE_Net (the Fourier-Chebyshev CAFE+ structure)."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from torch import Tensor, nn


class OfficialCafeAdapter(nn.Module):
    """Keep upstream batch handling local to the adapter."""

    def __init__(self, input_dim: int, output_dim: int, **options):
        super().__init__()
        path = Path(__file__).resolve().parent / "third_party/CAFE/model.py"
        if not path.is_file():
            raise FileNotFoundError("Missing CAFE. Run git submodule update --init --recursive")
        spec = spec_from_file_location("official_cafe_model", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {path}")
        upstream = module_from_spec(spec)
        spec.loader.exec_module(upstream)
        self.network = upstream.CAFE_Net(in_features=input_dim, out_features=output_dim, **options)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, coords: Tensor) -> Tensor:
        if coords.ndim != 2 or coords.shape[1] != self.input_dim:
            raise ValueError(f"Expected [N,{self.input_dim}] coordinates")
        output = self.network(coords.unsqueeze(0))
        if output.shape != (1, coords.shape[0], self.output_dim):
            raise ValueError(f"Unexpected upstream output shape: {output.shape}")
        return output.squeeze(0)
