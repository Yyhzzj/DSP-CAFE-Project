"""Generate the formal 2D experiment matrix.

5 models x 3 images x 2 resolutions x 3 seeds x mse = 90 configs,
plus cafe_plus loss comparison (fft / fft_weighted) = 36 configs.
Writes YAML configs under configs/formal_2d_v1/ and a manifest CSV.

Run from the repo root:

    python -B experiments/C_image_fitting/generate_formal_matrix.py
"""

import csv
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs" / "formal_2d_v1"
MANIFEST = CONFIG_DIR / "manifest.csv"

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

IMAGES = {
    "img04": "third_party/CAFE/data/04.png",
    "img0891": "third_party/CAFE/data/0891_half.png",
    "pepper": "third_party/CAFE/data/pepper.tiff",
}

RESOLUTIONS = [256, 512]
SEEDS = [42, 43, 44]

FFT_LOSS = {"input_layout": "image"}
FFT_WEIGHTED_LOSS = {"band_weights": {"low": 1.0, "mid": 1.0, "high": 2.0}, "mix": 0.5}


def build_config(model: str, params: dict, data_id: str, data_path: str,
                 resolution: int, seed: int, loss: str, loss_params: dict) -> dict:
    return {
        "experiment": {"kind": "formal", "experiment_name": f"f2v1_{model}",
                       "seed": seed, "task_type": "image"},
        "model": {"name": model, "input_dim": 2, "output_dim": 3, "params": params},
        "data": {"data_id": data_id, "data_path": data_path,
                 "grid_shape": [resolution, resolution], "normalize": True},
        "training": {"num_steps": 6000, "learning_rate": 0.02, "optimizer": "adam",
                     "weight_decay": 0.0, "scheduler": "cosine", "grad_clip": 1.0,
                     "log_interval": 200},
        "loss": {"name": loss, "params": loss_params},
        "evaluation": {"metrics": ["mse", "psnr"], "reference_peak": None,
                       "frequency": {"boundaries": [0.3333333333333333, 0.6666666666666666],
                                     "relative_energy_tol": 1.0e-12}},
        "output": {"root": "results", "save_checkpoint": True, "save_images": True},
        "device": {"device": "cuda"},
    }


def main() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for model, params in MODELS.items():
        for img_key, data_path in IMAGES.items():
            for res in RESOLUTIONS:
                for seed in SEEDS:
                    losses = [("mse", {})]
                    if model == "cafe_plus":
                        losses += [("fft", FFT_LOSS), ("fft_weighted", FFT_WEIGHTED_LOSS)]
                    for loss, loss_params in losses:
                        data_id = f"formal_{img_key}"
                        loss_suffix = "" if loss == "mse" else f"_{loss}"
                        job_id = f"f2v1_{model}_{img_key}_{res}_s{seed}{loss_suffix}"
                        cfg = build_config(model, params, data_id, data_path,
                                           res, seed, loss, loss_params)
                        fname = f"{job_id}.yaml"
                        with (CONFIG_DIR / fname).open("w", encoding="utf-8") as f:
                            f.write("# Formal 2D proposal (kind=formal not yet implemented).\n")
                            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
                        rows.append({
                            "job_id": job_id, "model": model, "loss": loss,
                            "resolution": res, "image": img_key, "data_id": data_id,
                            "seed": seed, "config": f"configs/formal_2d_v1/{fname}",
                        })

    with MANIFEST.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["job_id", "model", "loss", "resolution",
                                               "image", "data_id", "seed", "config"])
        writer.writeheader()
        writer.writerows(rows)

    n_mse = sum(1 for r in rows if r["loss"] == "mse")
    n_loss = sum(1 for r in rows if r["loss"] != "mse")
    print(f"Generated {len(rows)} configs ({n_mse} mse + {n_loss} loss-comparison).")
    print(f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
