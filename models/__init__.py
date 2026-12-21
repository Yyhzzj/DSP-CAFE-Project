"""Model registry: the two smoke fixtures plus the five formal baselines."""

from torch import nn

from cafe_adapter import OfficialCafeAdapter

from .cafe import CAFENet, CAFEPlusNet, RFFChebyshevMLP, RFFMLP
from .mlp import MLP
from .param_fields import MODEL_PARAM_FIELDS

class TinyMLP(nn.Sequential):
    """Small regression fixture used only to exercise the trainer."""

    def __init__(self, input_dim: int, output_dim: int, hidden_features: int):
        super().__init__(nn.Linear(input_dim, hidden_features), nn.Tanh(),
                         nn.Linear(hidden_features, output_dim))


MODEL_REGISTRY = {
    "tiny_mlp": TinyMLP,
    "official_cafe": OfficialCafeAdapter,
    "mlp": MLP,
    "rff": RFFMLP,
    "rff_chebyshev": RFFChebyshevMLP,
    "cafe": CAFENet,
    "cafe_plus": CAFEPlusNet,
}


def build_model(name: str, config: dict, input_dim: int, output_dim: int) -> nn.Module:
    """Construct a registered [N,D] -> [N,C] model using model.params."""
    if not isinstance(name, str) or name not in MODEL_REGISTRY:
        raise ValueError(f"Unregistered model: {name!r}")
    if not isinstance(config, dict) or {"input_dim", "output_dim"} & config.keys():
        raise ValueError("model.params must be a mapping without dimension overrides")
    expected = set(MODEL_PARAM_FIELDS[name])
    if set(config) != expected:
        raise ValueError(f"model.params for {name!r} requires exactly these keys: "
                         f"{sorted(expected)}; got {sorted(config)}")
    return MODEL_REGISTRY[name](input_dim=input_dim, output_dim=output_dim, **config)
