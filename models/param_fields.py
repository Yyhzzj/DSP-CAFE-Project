"""Exact `model.params` key set for every registered model.

`build_model` and `training_config.validate_config` both read this table, so a
new model is one entry in `MODEL_REGISTRY` plus one row here. Keeping the two
in the same package is what stops the config validator from drifting.
"""

MODEL_PARAM_FIELDS: dict[str, tuple[str, ...]] = {
    "tiny_mlp": ("hidden_features",),
    "official_cafe": ("hidden_features", "rff_mapping_size", "rff_scale",
                      "cheb_order", "num_branches", "hidden_layers"),
    "mlp": ("hidden_features", "hidden_layers"),
    "rff": ("rff_mapping_size", "rff_scale", "hidden_features", "hidden_layers"),
    "rff_chebyshev": ("rff_mapping_size", "rff_scale", "cheb_order",
                      "hidden_features", "hidden_layers"),
    "cafe": ("rff_mapping_size", "rff_scale", "num_branches",
             "hidden_features", "hidden_layers"),
    "cafe_plus": ("rff_mapping_size", "rff_scale", "cheb_order", "num_branches",
                  "hidden_features", "hidden_layers"),
}
