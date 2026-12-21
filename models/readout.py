"""Encoder and readout shared by every encoded model.

`FeatureReadout` is the single place that turns a forward pass into the
`forward_with_features` contract in docs/interface_spec.md: the returned
features come from the same forward pass as `model(coords)`, are already on the
model device/dtype, and are detached unless `detach=False` is requested.
"""

from typing import Iterable

from torch import Tensor, nn


class FeatureReadout:
    """Mixin: subclasses provide `_run` and `feature_names`."""

    def feature_names(self) -> tuple[str, ...]:
        raise NotImplementedError

    def _run(self, coords: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """One forward pass returning the prediction and every named layer."""
        raise NotImplementedError

    def forward_with_features(self, coords: Tensor, layers: Iterable[str], *,
                              detach: bool = True) -> tuple[Tensor, dict[str, Tensor]]:
        """Return the prediction plus the requested layers of the same pass.

        Unknown or structurally absent layer names raise KeyError instead of
        silently returning an empty dict.
        """
        requested = list(layers)
        available = self.feature_names()
        missing = [name for name in requested if name not in available]
        if missing:
            raise KeyError(f"{type(self).__name__} has no layer(s) {missing}; "
                           f"available: {list(available)}")
        prediction, values = self._run(coords)
        features = {name: (values[name].detach() if detach else values[name])
                    for name in requested}
        return prediction, features


def make_activation(name: str) -> nn.Module:
    activations = {"relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}
    if name not in activations:
        raise ValueError(f"Unsupported activation: {name!r}")
    return activations[name]()
