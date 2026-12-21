"""Model-side tests: encoders, product block, assembly order, upstream parity.

No downloads: the upstream checkout comes from the fixed submodule. When the
submodule is absent the parity class skips with a reason instead of failing.
"""

import unittest
from pathlib import Path

import torch
from torch import nn

from cafe_adapter import OfficialCafeAdapter
from models import MODEL_PARAM_FIELDS, MODEL_REGISTRY, build_model
from models.cafe import CAFEBlock, CAFENet, CAFEPlusNet, EncodedINR
from models.chebyshev import ChebyshevEncoder
from models.mlp import MLP
from models.rff import RandomFourierFeatures

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/CAFE/model.py"
BASELINES = ("mlp", "rff", "rff_chebyshev", "cafe", "cafe_plus")


def params(name: str, **override) -> dict:
    """Smallest faithful params for a registered model, optionally overridden."""
    base = {key: (30.0 if key == "rff_scale" else 6) for key in MODEL_PARAM_FIELDS[name]}
    base.update(override)
    return base


def grid(height: int, width: int) -> torch.Tensor:
    y, x = torch.meshgrid(torch.linspace(-1, 1, height), torch.linspace(-1, 1, width),
                          indexing="ij")
    return torch.stack((y, x), dim=-1).reshape(-1, 2)


def trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def strip_prefix(state: dict, prefix: str = "network.") -> dict:
    return {key[len(prefix):]: value for key, value in state.items()}


class RegistryTests(unittest.TestCase):
    def test_baselines_are_registered_with_declared_params(self):
        self.assertTrue(set(BASELINES) <= set(MODEL_REGISTRY))
        self.assertEqual(set(MODEL_REGISTRY), set(MODEL_PARAM_FIELDS))

    def test_every_registered_model_constructs_and_predicts(self):
        for name in MODEL_REGISTRY:
            with self.subTest(name=name):
                model = build_model(name, params(name), 2, 3)
                self.assertEqual(tuple(model(grid(4, 5)).shape), (20, 3))

    def test_params_must_match_the_declared_key_set(self):
        with self.assertRaisesRegex(ValueError, "Unregistered model"):
            build_model("typo", {}, 2, 3)
        with self.assertRaisesRegex(ValueError, "dimension overrides"):
            build_model("mlp", {**params("mlp"), "input_dim": 2}, 2, 3)
        with self.assertRaisesRegex(ValueError, "requires exactly these keys"):
            build_model("cafe", {"rff_mapping_size": 8}, 2, 3)
        with self.assertRaisesRegex(ValueError, "requires exactly these keys"):
            build_model("mlp", params("cafe"), 2, 3)


class FourierFeatureTests(unittest.TestCase):
    def test_values_and_layout(self):
        torch.manual_seed(0)
        encoder = RandomFourierFeatures(2, 5, 30.0)
        coords = grid(3, 4)
        features = encoder(coords)
        self.assertEqual(tuple(features.shape), (12, 10))
        projection = coords @ encoder.B.t()
        expected = torch.cat([torch.sin(2 * torch.pi * projection),
                              torch.cos(2 * torch.pi * projection)], dim=-1)
        torch.testing.assert_close(features, expected, rtol=0, atol=0)

    def test_frequency_matrix_is_frozen(self):
        encoder = RandomFourierFeatures(1, 4, 5.0)
        self.assertIn("B", encoder.state_dict())
        self.assertNotIn("B", dict(encoder.named_parameters()))
        self.assertFalse(encoder.B.requires_grad)
        net = nn.Sequential(encoder, nn.Linear(8, 1))
        optimizer = torch.optim.Adam(net.parameters(), lr=0.1)
        before = encoder.B.clone()
        optimizer.zero_grad()
        net(torch.linspace(-1, 1, 7).unsqueeze(1)).square().mean().backward()
        optimizer.step()
        torch.testing.assert_close(encoder.B, before, rtol=0, atol=0)

    def test_larger_scale_means_higher_frequencies(self):
        torch.manual_seed(0)
        smooth = RandomFourierFeatures(1, 3, 5.0)
        torch.manual_seed(0)
        rough = RandomFourierFeatures(1, 3, 50.0)
        coords = torch.linspace(-1, 1, 128).unsqueeze(1)
        self.assertGreater(rough(coords).diff(dim=0).abs().mean().item(),
                           smooth(coords).diff(dim=0).abs().mean().item())

    def test_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            RandomFourierFeatures(2, 3, 1.0)(torch.zeros(4, 3))
        with self.assertRaises(ValueError):
            RandomFourierFeatures(1, 0, 1.0)


class ChebyshevTests(unittest.TestCase):
    def test_dimension_major_layout(self):
        """T_0..T_{J-1} of each coordinate, concatenated per dimension."""
        for order in (1, 2, 3, 7):
            with self.subTest(order=order):
                coords = grid(4, 5)
                features = ChebyshevEncoder(2, order)(coords)
                self.assertEqual(tuple(features.shape), (20, 2 * order))
                for dim in range(2):
                    column = coords[:, dim]
                    torch.testing.assert_close(features[:, dim * order],
                                               torch.ones_like(column), rtol=0, atol=0)
                    if order > 1:
                        torch.testing.assert_close(features[:, dim * order + 1], column,
                                                   rtol=0, atol=0)
                    for n in range(2, order):
                        expected = (2 * column * features[:, dim * order + n - 1]
                                    - features[:, dim * order + n - 2])
                        torch.testing.assert_close(features[:, dim * order + n], expected,
                                                   rtol=1e-6, atol=1e-6)

    def test_closed_form_values(self):
        x = torch.tensor([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
        expected = torch.stack([torch.ones_like(x[:, 0]), x[:, 0],
                                2 * x[:, 0] ** 2 - 1, 4 * x[:, 0] ** 3 - 3 * x[:, 0]], dim=-1)
        torch.testing.assert_close(ChebyshevEncoder(1, 4)(x), expected, rtol=1e-6, atol=1e-6)

    def test_gradient_flows(self):
        coords = torch.linspace(-1, 1, 9).unsqueeze(1).requires_grad_()
        ChebyshevEncoder(1, 5)(coords).sum().backward()
        self.assertTrue(torch.isfinite(coords.grad).all())

    def test_upstream_extrapolates_and_clamp_is_opt_in(self):
        """Default matches upstream (no clamp); clamping must be requested."""
        outside = torch.tensor([[1.5], [-2.0]])
        free = ChebyshevEncoder(1, 4)(outside)
        self.assertGreater(free[:, -1].abs().max().item(), 1.0)
        clamped = ChebyshevEncoder(1, 4, clamp=True)(outside)
        self.assertLessEqual(clamped[:, -1].abs().max().item(), 1.0)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            ChebyshevEncoder(1, 0)
        with self.assertRaises(ValueError):
            ChebyshevEncoder(2, 3)(torch.zeros(4, 3))


class ProductTests(unittest.TestCase):
    def test_branches_are_parallel_and_product_is_elementwise(self):
        block = CAFEBlock(5, 3, 3)
        x = torch.randn(7, 5)
        branches = block.branch_outputs(x)
        torch.testing.assert_close(block(x), branches[0] * branches[1] * branches[2],
                                   rtol=0, atol=0)
        self.assertEqual(len(block.branches), 3)
        self.assertEqual(tuple(block(x).shape), (7, 3))

    def test_single_branch_is_a_linear_map(self):
        block = CAFEBlock(4, 2, 1)
        x = torch.randn(6, 4)
        torch.testing.assert_close(block(x), block.branches[0](x), rtol=0, atol=0)

    def test_product_creates_frequencies_absent_from_the_inputs(self):
        """cos(2pi*3t)*cos(2pi*5t) must contain 2 Hz and 8 Hz at amplitude 1/2."""
        n = 1024
        t = torch.arange(n).unsqueeze(1) / n  # unit sample spacing -> 1 Hz bins
        y = torch.cos(2 * torch.pi * 3 * t) * torch.cos(2 * torch.pi * 5 * t)
        spectrum = torch.fft.rfft(y[:, 0]).abs()
        self.assertGreater(spectrum[2].item(), 100)
        self.assertGreater(spectrum[8].item(), 100)
        self.assertAlmostEqual(spectrum[2].item() / n, 0.25, delta=1e-6)
        self.assertAlmostEqual(spectrum[8].item() / n, 0.25, delta=1e-6)


class StructureTests(unittest.TestCase):
    def test_encoded_width_accounting(self):
        cases = [("rff", 12), ("rff_chebyshev", 12 + 2 * 6), ("cafe", 12),
                 ("cafe_plus", 12 + 2 * 6)]
        for name, encoded in cases:
            with self.subTest(model=name):
                model = build_model(name, params(name, hidden_features=0), 2, 3)
                self.assertEqual(model.encoded_dim, encoded)
                self.assertEqual(model.hidden_features, encoded)
                self.assertEqual(tuple(model(grid(4, 5)).shape), (20, 3))

    def test_explicit_width_is_kept(self):
        model = build_model("cafe_plus", params("cafe_plus", hidden_features=17), 2, 3)
        self.assertEqual(model.encoded_dim, 12 + 2 * 6)
        self.assertEqual(model.hidden_features, 17)

    def test_signal_branch_runs(self):
        coords = torch.linspace(-1, 1, 32).unsqueeze(1)
        for name in BASELINES:
            with self.subTest(name=name):
                model = build_model(name, params(name), 1, 1)
                prediction = model(coords)
                self.assertEqual(tuple(prediction.shape), (32, 1))
                self.assertTrue(torch.isfinite(prediction).all())

    def test_product_block_presence_matches_the_ablation(self):
        self.assertIsNone(build_model("rff", params("rff"), 2, 3).mult_block)
        self.assertIsNone(build_model("rff_chebyshev", params("rff_chebyshev"), 2, 3).mult_block)
        self.assertIsInstance(build_model("cafe", params("cafe"), 2, 3).mult_block, CAFEBlock)
        self.assertIsInstance(build_model("cafe_plus", params("cafe_plus"), 2, 3).mult_block,
                              CAFEBlock)
        self.assertIsNone(build_model("cafe", params("cafe"), 2, 3).encoder_cheb)
        self.assertIsNotNone(build_model("cafe_plus", params("cafe_plus"), 2, 3).encoder_cheb)

    def test_invalid_orders_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "cheb_order"):
            CAFEPlusNet(1, 1, cheb_order=0)
        with self.assertRaisesRegex(ValueError, "num_branches"):
            CAFEBlock(4, 2, 0)

    def test_linear_layer_count_matches_backbone_depth(self):
        for depth in (0, 1, 2, 3):
            with self.subTest(depth=depth):
                model = MLP(1, 1, hidden_features=8, hidden_layers=depth)
                linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
                self.assertEqual(len(linears), depth + 1)


@unittest.skipUnless(UPSTREAM.is_file(), "third_party/CAFE is absent: run git submodule update --init")
class OfficialParityTests(unittest.TestCase):
    """Same weights, same input, same output: cafe_plus must equal upstream exactly."""

    CASES = [
        dict(input_dim=1, output_dim=1, rff_mapping_size=3, rff_scale=30.0, cheb_order=2,
             num_branches=3, hidden_features=6, hidden_layers=1),
        dict(input_dim=2, output_dim=3, rff_mapping_size=6, rff_scale=30.0, cheb_order=4,
             num_branches=3, hidden_features=0, hidden_layers=1),
        dict(input_dim=2, output_dim=3, rff_mapping_size=5, rff_scale=12.5, cheb_order=1,
             num_branches=1, hidden_features=9, hidden_layers=0),
        dict(input_dim=2, output_dim=3, rff_mapping_size=5, rff_scale=30.0, cheb_order=3,
             num_branches=2, hidden_features=7, hidden_layers=2),
        dict(input_dim=1, output_dim=2, rff_mapping_size=4, rff_scale=45.0, cheb_order=6,
             num_branches=4, hidden_features=11, hidden_layers=3),
        dict(input_dim=2, output_dim=3, rff_mapping_size=88, rff_scale=30.0, cheb_order=30,
             num_branches=3, hidden_features=236, hidden_layers=1),
    ]

    def test_shared_weights_reproduce_upstream_output(self):
        for case in self.CASES:
            with self.subTest(**case):
                torch.manual_seed(1)
                mine = CAFEPlusNet(**case)
                official = OfficialCafeAdapter(**case)
                mine.load_state_dict(strip_prefix(official.state_dict()))  # strict on purpose
                coords = (grid(5, 6) if case["input_dim"] == 2
                          else torch.linspace(-1, 1, 30).unsqueeze(1))
                with torch.no_grad():
                    torch.testing.assert_close(mine(coords), official(coords), rtol=0, atol=0)

    def test_parameter_budget_matches(self):
        case = dict(input_dim=2, output_dim=3, rff_mapping_size=6, rff_scale=30.0,
                    cheb_order=4, num_branches=3, hidden_features=10, hidden_layers=1)
        mine, official = CAFEPlusNet(**case), OfficialCafeAdapter(**case)
        self.assertEqual(trainable(mine), trainable(official.network))
        # Frozen matrix: Parameter upstream (counted in parameters()), buffer here.
        self.assertEqual(sum(p.numel() for p in mine.parameters()) + mine.encoder_rff.B.numel(),
                         sum(p.numel() for p in official.parameters()))

    def test_default_config_width_is_the_upstream_one(self):
        """The yaml default (M=88, J=30, hidden=236) must equal upstream's auto width."""
        model = CAFEPlusNet(2, 3, rff_mapping_size=88, rff_scale=30.0, cheb_order=30,
                            num_branches=3, hidden_features=0, hidden_layers=1)
        self.assertEqual(model.encoded_dim, 236)
        self.assertEqual(model.hidden_features, 236)


class FeatureInterfaceTests(unittest.TestCase):
    def test_keys_and_shapes_for_every_encoded_model(self):
        expected = {
            "rff": ("encoder_rff", "encoded", "backbone"),
            "rff_chebyshev": ("encoder_rff", "encoder_cheb", "encoded", "backbone"),
            "cafe": ("encoder_rff", "encoded", "mult_block", "backbone"),
            "cafe_plus": ("encoder_rff", "encoder_cheb", "encoded", "mult_block", "backbone"),
        }
        for name, names in expected.items():
            with self.subTest(model=name):
                model = build_model(name, params(name), 2, 3)
                self.assertEqual(model.feature_names(), names)
                prediction, features = model.forward_with_features(grid(4, 5), names)
                self.assertEqual(set(features), set(names))
                self.assertEqual(tuple(features["encoded"].shape), (20, model.encoded_dim))
                self.assertEqual(tuple(features["backbone"].shape), (20, model.hidden_features))
                torch.testing.assert_close(model(grid(4, 5)), prediction, rtol=0, atol=0)

    def test_encoded_is_the_concatenation_of_the_encoders(self):
        model = build_model("cafe_plus", params("cafe_plus"), 2, 3)
        _, features = model.forward_with_features(grid(3, 4), ["encoder_rff", "encoder_cheb",
                                                               "encoded"])
        torch.testing.assert_close(features["encoded"],
                                   torch.cat([features["encoder_rff"],
                                              features["encoder_cheb"]], dim=-1), rtol=0, atol=0)

    def test_features_are_detached_by_default(self):
        model = build_model("cafe_plus", params("cafe_plus"), 2, 3)
        _, features = model.forward_with_features(grid(4, 5), ["mult_block"])
        self.assertFalse(features["mult_block"].requires_grad)
        _, live = model.forward_with_features(grid(4, 5), ["mult_block"], detach=False)
        self.assertTrue(live["mult_block"].requires_grad)

    def test_subset_request_is_allowed_and_unknown_layer_raises(self):
        model = build_model("cafe", params("cafe"), 2, 3)
        _, features = model.forward_with_features(grid(3, 3), ["mult_block"])
        self.assertEqual(set(features), {"mult_block"})
        with self.assertRaises(KeyError):
            model.forward_with_features(torch.zeros(3, 2), ["no_such_layer"])
        with self.assertRaises(KeyError):
            model.forward_with_features(torch.zeros(3, 2), ["encoder_cheb"])  # cafe has none
        with self.assertRaises(KeyError):
            build_model("mlp", params("mlp"), 2, 3).forward_with_features(
                torch.zeros(3, 2), ["encoded"])

    def test_mlp_reports_its_readout(self):
        model = build_model("mlp", params("mlp"), 2, 3)
        self.assertEqual(model.feature_names(), ("backbone",))
        _, features = model.forward_with_features(grid(3, 4), ["backbone"])
        self.assertEqual(tuple(features["backbone"].shape), (12, model.hidden_features))


class TrainingReadinessTests(unittest.TestCase):
    def test_all_trainable_parameters_receive_finite_gradients(self):
        coords, target = grid(5, 6), torch.randn(30, 3)
        for name in BASELINES:
            with self.subTest(name=name):
                model = build_model(name, params(name, hidden_features=8), 2, 3)
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
                optimizer.zero_grad()
                loss = (model(coords) - target).square().mean()
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                for param_name, param in model.named_parameters():
                    if param.requires_grad:
                        self.assertIsNotNone(param.grad, param_name)
                        self.assertTrue(torch.isfinite(param.grad).all(), param_name)
                optimizer.step()

    def test_frozen_frequencies_stay_out_of_the_optimizer(self):
        model = build_model("cafe_plus", params("cafe_plus"), 2, 3)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        named = {id(p) for _, p in model.named_parameters()}
        self.assertEqual(optimized, named)
        self.assertNotIn("encoder_rff.B", dict(model.named_parameters()))
        self.assertIn("encoder_rff.B", model.state_dict())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable in this PyTorch runtime")
class DeviceTests(unittest.TestCase):
    def test_forward_matches_cpu(self):
        model = build_model("cafe_plus", params("cafe_plus", hidden_features=10), 2, 3)
        coords = grid(4, 5)
        expected = model(coords)
        moved = build_model("cafe_plus", params("cafe_plus", hidden_features=10), 2, 3).cuda()
        moved.load_state_dict(model.state_dict())
        torch.testing.assert_close(moved(coords.cuda()).cpu(), expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
