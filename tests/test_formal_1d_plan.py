import unittest
from copy import deepcopy

import yaml

from scripts.plan_1d import ROOT, expected
from training_config import validate_config


class FormalPlanTests(unittest.TestCase):
    def test_matrix_and_gate(self):
        plans = list(expected())
        self.assertEqual(len(plans), 30)
        for key, cfg, _ in plans:
            path = ROOT / "configs/formal_1d_v1" / (key + ".yaml")
            self.assertEqual(yaml.safe_load(path.read_text(encoding="utf8")), cfg)
            with self.assertRaises(ValueError):
                validate_config(cfg)
            for kind in ("pilot", "smoke"):
                altered = deepcopy(cfg)
                altered["experiment"]["kind"] = kind
                with self.assertRaises(ValueError):
                    validate_config(altered)

    def test_image_still_closed(self):
        path = ROOT / "configs/pilot_v1/256_cafe_plus_mse.yaml"
        image = yaml.safe_load(path.read_text(encoding="utf8"))
        image["experiment"]["kind"] = "formal"
        with self.assertRaises(ValueError):
            validate_config(image)
