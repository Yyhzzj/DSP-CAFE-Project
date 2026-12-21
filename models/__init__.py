"""Model registry: the two smoke fixtures plus the five formal baselines."""

import math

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


def validate_model_params(name: str, config: dict) -> None:
    """Check the public factory contract without allocating a model or consuming RNG."""
    if not isinstance(name, str) or name not in MODEL_REGISTRY:
        raise ValueError(f"Unregistered model: {name!r}")
    if not isinstance(config, dict) or {"input_dim", "output_dim"} & config.keys():
        raise ValueError("model.params must be a mapping without dimension overrides")
    expected = set(MODEL_PARAM_FIELDS[name])
    if set(config) != expected:
        raise ValueError(f"model.params for {name!r} requires exactly these keys: "
                         f"{sorted(expected)}; got {sorted(map(str, config))}")
    for key, value in config.items():
        if key == "rff_scale":
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid rff_scale: {value!r}")
            continue
        # Only encoders can infer their width. A zero-layer backbone is identity.
        auto_width = key == "hidden_features" and "rff_mapping_size" in expected
        minimum = 0 if auto_width or key == "hidden_layers" else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name}.{key} requires an integer >= {minimum}, got {value!r}")


def build_model(name: str, config: dict, input_dim: int, output_dim: int) -> nn.Module:
    """Construct a registered [N,D] -> [N,C] model using model.params."""
    validate_model_params(name, config)
    return MODEL_REGISTRY[name](input_dim=input_dim, output_dim=output_dim, **config)
