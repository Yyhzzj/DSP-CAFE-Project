"""Smoke model registry. Formal baselines are not registered yet."""

from torch import nn

from cafe_adapter import OfficialCafeAdapter


class TinyMLP(nn.Sequential):
    """Small regression fixture used only to exercise the trainer."""

    def __init__(self, input_dim: int, output_dim: int, hidden_features: int):
        super().__init__(nn.Linear(input_dim, hidden_features), nn.Tanh(),
                         nn.Linear(hidden_features, output_dim))


MODEL_REGISTRY = {
    "tiny_mlp": TinyMLP,
    "official_cafe": OfficialCafeAdapter,
}


def build_model(name: str, config: dict, input_dim: int, output_dim: int) -> nn.Module:
    """Construct a registered [N,D] -> [N,C] model using model.params."""
    if not isinstance(name, str) or name not in MODEL_REGISTRY:
        raise ValueError(f"Unregistered model: {name!r}")
    if not isinstance(config, dict) or {"input_dim", "output_dim"} & config.keys():
        raise ValueError("model.params must be a mapping without dimension overrides")
    return MODEL_REGISTRY[name](input_dim=input_dim, output_dim=output_dim, **config)
