"""Model parameters must have the same meaning in YAML and the public factory."""

import unittest
from pathlib import Path

import torch

from models import MODEL_PARAM_FIELDS, build_model
from training_config import load_config, validate_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ENCODED = ("rff", "rff_chebyshev", "cafe", "cafe_plus", "official_cafe")


class ModelConfigTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(CONFIGS / "smoke_tiny.yaml")

    def specify(self, name, **changes):
        params = {key: 3 for key in MODEL_PARAM_FIELDS[name]}
        params.update(changes)
        self.cfg["model"].update(name=name, params=params)
        return params

    def reject(self, name, key, value):
        params = self.specify(name, **{key: value})
        with self.assertRaisesRegex(ValueError, key):
            validate_config(self.cfg)
        with self.assertRaisesRegex(ValueError, key):
            build_model(name, params, 2, 3)

    def test_auto_width_and_zero_backbone(self):
        for name in ENCODED:
            with self.subTest(model=name):
                params = self.specify(name, hidden_features=0, hidden_layers=0)
                validate_config(self.cfg)
                model = build_model(name, params, 2, 3)
                net = model.network if name == "official_cafe" else model
                self.assertIsInstance(net.backbone.net, torch.nn.Identity)
                self.assertEqual(net.out_linear.in_features, 6 + 2 * params.get("cheb_order", 0))
                self.assertEqual(model(torch.zeros(4, 2)).shape, (4, 3))

    def test_zero_layer_mlp_is_linear(self):
        params = self.specify("mlp", hidden_layers=0)
        validate_config(self.cfg)
        model = build_model("mlp", params, 2, 3)
        x = torch.randn(4, 2)
        self.assertTrue(torch.equal(model(x), model.out_linear(x)))

    def test_plain_widths_are_positive(self):
        for name in ("mlp", "tiny_mlp"):
            self.reject(name, "hidden_features", 0)
        self.reject("tiny_mlp", "hidden_layers", 0)

    def test_invalid_sizes_and_scales(self):
        for name, keys in MODEL_PARAM_FIELDS.items():
            for key in keys:
                invalid = [-1, False, True, float("nan"), float("inf"), "0", None]
                if key != "rff_scale":
                    invalid.extend([0.0, 1.5])
                if key not in ("hidden_layers", "hidden_features"):
                    invalid.append(0)
                for value in invalid:
                    with self.subTest(model=name, key=key, value=value):
                        self.reject(name, key, value)

    def test_legacy_templates(self):
        for template in ("tiny", "cafe", "frequency_signal", "frequency_image"):
            spec = load_config(CONFIGS / f"smoke_{template}.yaml")["model"]
            model = build_model(spec["name"], spec["params"], spec["input_dim"], spec["output_dim"])
            self.assertEqual(model(torch.zeros(1, spec["input_dim"])).shape, (1, spec["output_dim"]))
