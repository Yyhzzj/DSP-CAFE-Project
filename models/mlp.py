"""Plain coordinate MLP: the lowest baseline, with no positional encoding."""

from torch import Tensor, nn

from .readout import FeatureReadout, make_activation


class MLP(FeatureReadout, nn.Module):
    """`hidden_layers` hidden blocks of width `hidden_features`, then a linear head."""

    def __init__(self, input_dim: int, output_dim: int, hidden_features: int,
                 hidden_layers: int = 1, activation: str = "relu"):
        super().__init__()
        if input_dim < 1 or output_dim < 1 or hidden_features < 1 or hidden_layers < 0:
            raise ValueError("input_dim/output_dim/hidden_features must be >= 1, "
                             "hidden_layers >= 0")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        # No encoding, so the encoded width is the coordinate width.
        self.encoded_dim = input_dim

        layers = []
        width = input_dim
        for _ in range(hidden_layers):
            layers.extend([nn.Linear(width, hidden_features), make_activation(activation)])
            width = hidden_features
        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()
        self.out_linear = nn.Linear(width, output_dim)

    def feature_names(self) -> tuple[str, ...]:
        return ("backbone",)

    def _run(self, coords: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        if coords.ndim != 2 or coords.shape[1] != self.input_dim:
            raise ValueError(f"Expected [N,{self.input_dim}] coordinates")
        hidden = self.backbone(coords)
        return self.out_linear(hidden), {"backbone": hidden}

    def forward(self, coords: Tensor) -> Tensor:
        return self._run(coords)[0]
