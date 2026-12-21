"""End-to-end loss registration and CAFE+ gradient checks on the public smoke configs."""

import tempfile
import unittest
from pathlib import Path

import torch

from losses import build_loss
from scripts.gpu_worker import initial_hash
from train import prepare
from training_config import load_config, validate_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs/experiments/fft"


class FFTIntegrationTests(unittest.TestCase):
    def test_weighted_requires_shared_settings_before_prepare(self):
        for task in ("signal", "image"):
            cfg = load_config(CONFIGS / f"{task}_fft_weighted.yaml")
            cfg["evaluation"].pop("frequency")
            with self.assertRaisesRegex(ValueError, "evaluation.frequency"):
                validate_config(cfg)
            cfg["evaluation"]["frequency"] = None
            with self.assertRaisesRegex(ValueError, "evaluation.frequency"):
                prepare(cfg)
            cfg["loss"] = {"name": "fft", "params": {"input_layout": task}}
            trainer, coords, target = prepare(cfg)
            metrics, _ = trainer._measure(coords, target)
            self.assertIsNone(metrics["low_freq_error"])
            self.assertAlmostEqual(metrics["loss"], metrics["train_mse"], places=6)

    def test_task_mismatch_rejected_by_factory(self):
        with self.assertRaisesRegex(ValueError, "match experiment.task_type"):
            build_loss("fft", {"input_layout": "image"}, task_type="signal")

    def test_formal_remains_closed(self):
        cfg = load_config(CONFIGS / "image_fft_weighted.yaml")
        cfg["experiment"]["kind"] = "formal"
        with self.assertRaisesRegex(ValueError, "kind=smoke"):
            prepare(cfg)

    def test_official_adapter_fft_config(self):
        cfg = load_config(CONFIGS.parent / "fft_loss.yaml")
        with tempfile.TemporaryDirectory() as temp:
            cfg["output"]["root"] = temp
            trainer, coords, target = prepare(cfg)
            history = trainer.fit(coords, target)
            self.assertEqual(history[-1]["step"], 5)
            self.assertAlmostEqual(history[-1]["loss"], history[-1]["train_mse"], places=6)

    def test_cafe_plus_cpu(self):
        self.check_paired_training("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cafe_plus_cuda(self):
        self.check_paired_training("cuda")

    def check_paired_training(self, device):
        for task in ("signal", "image"):
            baseline = None
            for name in ("mse", "fft", "fft_weighted"):
                with self.subTest(task=task, loss=name), tempfile.TemporaryDirectory() as temp:
                    cfg = load_config(CONFIGS / f"{task}_{name}.yaml")
                    cfg["device"]["device"] = device
                    cfg["output"]["root"] = temp
                    trainer, coords, target = prepare(cfg)
                    model = trainer.model
                    before = initial_hash(model)
                    settings = {k: v for k, v in cfg.items() if k not in ("loss", "output")}
                    if name == "mse":
                        baseline = (before, settings)
                    self.assertEqual((before, settings), baseline)

                    prediction = model(coords)
                    loss = trainer._objective(prediction, target)
                    params = [p for p in model.parameters() if p.requires_grad]
                    grads = torch.autograd.grad(loss, [prediction, *params], retain_graph=True)
                    # Independent float64 adjoint on the time/space axes with channels last.
                    residual = (prediction.detach() - target).double()
                    filtered = residual
                    if name == "fft_weighted":
                        weight = trainer.criterion.weight
                        self.assertEqual(weight.device, coords.device)
                        axes = tuple(range(weight.ndim))
                        spectrum = torch.fft.fftn(residual.reshape(*weight.shape, -1), dim=axes)
                        adjoint = torch.fft.ifftn(spectrum * weight[..., None], dim=axes).real
                        mix = cfg["loss"]["params"]["mix"]
                        filtered = (1 - mix) * residual + mix * adjoint.reshape_as(residual)
                    expected = (residual * filtered).mean().float()
                    upstream = (2 * filtered / residual.numel()).float()
                    reference = torch.autograd.grad(prediction, params, upstream)
                    torch.testing.assert_close(loss, expected, atol=2e-7, rtol=2e-6)
                    torch.testing.assert_close(grads[0], upstream, atol=2e-7, rtol=2e-6)
                    torch.testing.assert_close(grads[1:], reference, atol=2e-6, rtol=2e-5)

                    history = trainer.fit(coords, target)
                    self.assertEqual([row["step"] for row in history], [0, 2, 4, 5])
                    self.assertNotEqual(initial_hash(model), before)
                    self.assertEqual(load_config(trainer.output_dir / "config.yaml"), cfg)
                    with torch.no_grad():
                        last = model(coords)
                    for label in ("best", "last"):
                        saved = torch.load(trainer.output_dir / f"{label}_model.pth",
                                           weights_only=True, map_location=device)
                        model.load_state_dict(saved["model"])
                        metrics, restored = trainer._measure(coords, target)
                        for key in ("loss", "train_mse", "frequency_mse"):
                            self.assertAlmostEqual(metrics[key], saved["metrics"][key], places=6)
                        if label == "last":
                            torch.testing.assert_close(last, restored)
