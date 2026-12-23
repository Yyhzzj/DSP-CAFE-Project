"""CPU small-scale pre-check for the five formal 2D baselines.

Runs each model (mlp / rff / rff_chebyshev / cafe / cafe_plus) through the
shared trainer on the registered pilot image at 256x256, 20 updates, CPU only.
Verifies construction, forward/backward and the parameter-matched budget.

Run from the repo root:

    python -B experiments/C_image_fitting/precheck_five_models.py
"""

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]

from train import prepare
from training_config import load_config

ROOT = Path(__file__).resolve().parents[2]

MODELS = {
    "mlp": {"hidden_features": 272, "hidden_layers": 4},
    "rff": {"rff_mapping_size": 88, "rff_scale": 30.0,
            "hidden_features": 392, "hidden_layers": 1},
    "rff_chebyshev": {"rff_mapping_size": 88, "rff_scale": 30.0, "cheb_order": 30,
                      "hidden_features": 368, "hidden_layers": 1},
    "cafe": {"rff_mapping_size": 88, "rff_scale": 30.0, "num_branches": 3,
             "hidden_features": 276, "hidden_layers": 1},
    "cafe_plus": {"rff_mapping_size": 88, "rff_scale": 30.0, "cheb_order": 30,
                  "num_branches": 3, "hidden_features": 236, "hidden_layers": 1},
}


def main() -> None:
    print(f"{'model':14} {'params':>8} {'final_mse':>12} {'final_psnr':>10}")
    with tempfile.TemporaryDirectory() as tmp:
        for name, params in MODELS.items():
            cfg = load_config(ROOT / "configs/pilot_v1/256_mlp_mse.yaml")
            cfg["model"] = {"name": name, "input_dim": 2, "output_dim": 3, "params": params}
            cfg["training"]["num_steps"] = 20
            cfg["device"]["device"] = "cpu"
            cfg["output"]["root"] = str(Path(tmp) / name)
            trainer, coords, target = prepare(cfg)
            trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
            history = trainer.fit(coords, target)
            final = history[-1]
            print(f"{name:14} {trainable:>8} {final['mse']:>12.6f} {final['psnr']:>10.2f}")
    print("CPU pre-check completed.")


if __name__ == "__main__":
    main()
