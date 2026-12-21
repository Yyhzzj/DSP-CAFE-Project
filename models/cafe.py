"""Fourier/Chebyshev encoders with the element-wise product block.

The four encoded models differ only in which encoders feed the readout and
whether the branches multiply:

| model           | encoders        | product |
|-----------------|-----------------|---------|
| rff             | RFF             | no      |
| rff_chebyshev   | RFF + Chebyshev | no      |
| cafe            | RFF             | yes     |
| cafe_plus       | RFF + Chebyshev | yes     |

`cafe_plus` is structurally the upstream `CAFE_Net`; the parity test loads
upstream weights into it and requires bit-identical outputs.
"""

import torch
from torch import Tensor, nn

from .chebyshev import ChebyshevEncoder
from .readout import FeatureReadout, make_activation
from .rff import RandomFourierFeatures

DEFAULT_RFF_MAPPING_SIZE = 88
DEFAULT_RFF_SCALE = 30.0
DEFAULT_CHEB_ORDER = 30
DEFAULT_NUM_BRANCHES = 3


class CAFEBlock(nn.Module):
    """Parallel linear branches combined by element-wise product."""

    def __init__(self, in_features: int, hidden_features: int, num_branches: int = 3):
        super().__init__()
        if num_branches < 1:
            raise ValueError("num_branches must be >= 1")
        self.num_branches = num_branches
        self.branches = nn.ModuleList([
            nn.Linear(in_features, hidden_features) for _ in range(num_branches)
        ])

    def branch_outputs(self, x: Tensor) -> list[Tensor]:
        return [branch(x) for branch in self.branches]

    def forward(self, x: Tensor) -> Tensor:
        outputs = self.branch_outputs(x)
        product = outputs[0]
        for output in outputs[1:]:
            product = product * output
        return product


class BackboneMLP(nn.Module):
    """`hidden_layers` hidden blocks; zero layers means the features pass through."""

    def __init__(self, hidden_features: int, hidden_layers: int, activation: str = "relu"):
        super().__init__()
        if hidden_features < 1 or hidden_layers < 0:
            raise ValueError("hidden_features must be >= 1, hidden_layers >= 0")
        layers = []
        for _ in range(hidden_layers):
            layers.extend([nn.Linear(hidden_features, hidden_features),
                           make_activation(activation)])
        self.net = nn.Sequential(*layers) if layers else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class EncodedINR(FeatureReadout, nn.Module):
    """Coordinate encoders -> (product block | projection) -> backbone -> head."""

    def __init__(self, input_dim: int, output_dim: int, *,
                 rff_mapping_size: int = DEFAULT_RFF_MAPPING_SIZE,
                 rff_scale: float = DEFAULT_RFF_SCALE,
                 cheb_order: int | None = DEFAULT_CHEB_ORDER,
                 num_branches: int = DEFAULT_NUM_BRANCHES,
                 hidden_features: int = 0,
                 hidden_layers: int = 1,
                 activation: str = "relu",
                 use_product: bool = True):
        super().__init__()
        if cheb_order is not None and cheb_order < 1:
            raise ValueError("cheb_order must be >= 1")

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.rff_mapping_size = rff_mapping_size
        self.rff_scale = rff_scale
        self.cheb_order = cheb_order
        self.num_branches = num_branches
        self.hidden_layers = hidden_layers
        self.use_product = use_product

        self.encoder_rff = RandomFourierFeatures(input_dim, rff_mapping_size, rff_scale)
        self.encoder_cheb = (ChebyshevEncoder(input_dim, cheb_order)
                            if cheb_order is not None else None)
        self.encoded_dim = self.encoder_rff.out_features + (
            self.encoder_cheb.out_features if self.encoder_cheb is not None else 0)
        # 0 keeps upstream's "widen to the encoded width" behaviour.
        self.hidden_features = hidden_features or self.encoded_dim

        if use_product:
            self.mult_block = CAFEBlock(self.encoded_dim, self.hidden_features, num_branches)
            self.projection = None
        else:
            self.mult_block = None
            self.projection = nn.Sequential(
                nn.Linear(self.encoded_dim, self.hidden_features), make_activation(activation))
        self.backbone = BackboneMLP(self.hidden_features, hidden_layers, activation)
        self.out_linear = nn.Linear(self.hidden_features, output_dim)

    def feature_names(self) -> tuple[str, ...]:
        names = ["encoder_rff"]
        if self.encoder_cheb is not None:
            names.append("encoder_cheb")
        names.append("encoded")
        if self.mult_block is not None:
            names.append("mult_block")
        names.append("backbone")
        return tuple(names)

    def _run(self, coords: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        if coords.ndim != 2 or coords.shape[1] != self.input_dim:
            raise ValueError(f"Expected [N,{self.input_dim}] coordinates")
        rff = self.encoder_rff(coords)
        values = {"encoder_rff": rff}
        if self.encoder_cheb is not None:
            cheb = self.encoder_cheb(coords)
            values["encoder_cheb"] = cheb
            encoded = torch.cat([rff, cheb], dim=-1)
        else:
            encoded = rff
        values["encoded"] = encoded
        mixed = (self.mult_block(encoded) if self.mult_block is not None
                 else self.projection(encoded))
        if self.mult_block is not None:
            values["mult_block"] = mixed
        hidden = self.backbone(mixed)
        values["backbone"] = hidden
        return self.out_linear(hidden), values

    def forward(self, coords: Tensor) -> Tensor:
        return self._run(coords)[0]


class RFFMLP(EncodedINR):
    """Random Fourier features, then a plain MLP readout."""

    def __init__(self, input_dim: int, output_dim: int,
                 rff_mapping_size: int = DEFAULT_RFF_MAPPING_SIZE,
                 rff_scale: float = DEFAULT_RFF_SCALE,
                 hidden_features: int = 0, hidden_layers: int = 1,
                 activation: str = "relu"):
        super().__init__(input_dim, output_dim, rff_mapping_size=rff_mapping_size,
                         rff_scale=rff_scale, cheb_order=None,
                         hidden_features=hidden_features, hidden_layers=hidden_layers,
                         activation=activation, use_product=False)


class RFFChebyshevMLP(EncodedINR):
    """Both encoders concatenated, product block removed (ablation of CAFE+)."""

    def __init__(self, input_dim: int, output_dim: int,
                 rff_mapping_size: int = DEFAULT_RFF_MAPPING_SIZE,
                 rff_scale: float = DEFAULT_RFF_SCALE,
                 cheb_order: int = DEFAULT_CHEB_ORDER,
                 hidden_features: int = 0, hidden_layers: int = 1,
                 activation: str = "relu"):
        super().__init__(input_dim, output_dim, rff_mapping_size=rff_mapping_size,
                         rff_scale=rff_scale, cheb_order=cheb_order,
                         hidden_features=hidden_features, hidden_layers=hidden_layers,
                         activation=activation, use_product=False)


class CAFENet(EncodedINR):
    """Fourier encoding with the product block, no Chebyshev branch."""

    def __init__(self, input_dim: int, output_dim: int,
                 rff_mapping_size: int = DEFAULT_RFF_MAPPING_SIZE,
                 rff_scale: float = DEFAULT_RFF_SCALE,
                 num_branches: int = DEFAULT_NUM_BRANCHES,
                 hidden_features: int = 0, hidden_layers: int = 1,
                 activation: str = "relu"):
        super().__init__(input_dim, output_dim, rff_mapping_size=rff_mapping_size,
                         rff_scale=rff_scale, cheb_order=None, num_branches=num_branches,
                         hidden_features=hidden_features, hidden_layers=hidden_layers,
                         activation=activation, use_product=True)


class CAFEPlusNet(EncodedINR):
    """Upstream CAFE+: Fourier + Chebyshev -> product block -> backbone."""

    def __init__(self, input_dim: int, output_dim: int,
                 rff_mapping_size: int = DEFAULT_RFF_MAPPING_SIZE,
                 rff_scale: float = DEFAULT_RFF_SCALE,
                 cheb_order: int = DEFAULT_CHEB_ORDER,
                 num_branches: int = DEFAULT_NUM_BRANCHES,
                 hidden_features: int = 0, hidden_layers: int = 1,
                 activation: str = "relu"):
        super().__init__(input_dim, output_dim, rff_mapping_size=rff_mapping_size,
                         rff_scale=rff_scale, cheb_order=cheb_order,
                         num_branches=num_branches, hidden_features=hidden_features,
                         hidden_layers=hidden_layers, activation=activation,
                         use_product=True)
