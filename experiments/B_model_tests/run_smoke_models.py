"""B: run every baseline through the public Trainer, once per task type.

Uses the widths from param_table.csv so the five models are compared at a
matched parameter budget. Configs are derived from the committed smoke yamls
(read-only), outputs go to a temporary directory, and one row per run is
appended to runs.csv.

    python -B experiments/B_model_tests/run_smoke_models.py
"""

import csv
import json
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models import MODEL_PARAM_FIELDS  # noqa: E402
from train import prepare  # noqa: E402
from training_config import validate_config  # noqa: E402

HERE = Path(__file__).resolve().parent
TEMPLATES = {"image": ROOT / "configs/smoke_cafe.yaml",
             "signal": ROOT / "configs/smoke_frequency_signal.yaml"}
TASKS = {"image": ("2D", 2, 3), "signal": ("1D", 1, 1)}
OUT = HERE / "runs.csv"
FIELDS = ["task", "dimension", "model", "hidden_features", "hidden_layers", "params",
          "trainable_parameters", "step", "mse", "psnr", "loss", "seconds"]


def shaped(value, digits: int):
    """signal runs have no reference peak, so psnr may legitimately be None."""
    return None if value is None else round(value, digits)


def widths() -> dict[tuple[str, str], tuple[int, int]]:
    """(task, model) -> (hidden_features, hidden_layers) from param_table.csv."""
    table = {}
    with (HERE / "param_table.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            model = row["model"].split(" ")[0]
            if model == "cafe_plus" and "upstream" in row["model"]:
                continue
            task = "image" if row["dimension"] == "2D" else "signal"
            table[(task, model)] = (int(row["hidden_features"]), int(row["hidden_layers"]))
    return table


def model_params(model: str, hidden: int, depth: int) -> dict:
    base = {"rff_mapping_size": 88, "rff_scale": 30.0, "cheb_order": 30, "num_branches": 3}
    params = {key: base[key] for key in base if key in MODEL_PARAM_FIELDS[model]}
    params.update(hidden_features=hidden, hidden_layers=depth)
    return params


def build_config(template: dict, model: str, hidden: int, depth: int, task: str,
                 output_root: Path) -> dict:
    cfg = deepcopy(template)
    _, input_dim, output_dim = TASKS[task]
    cfg["model"] = {"name": model, "input_dim": input_dim, "output_dim": output_dim,
                    "params": model_params(model, hidden, depth)}
    cfg["experiment"]["experiment_name"] = f"B_{model}"
    cfg["output"].update(root=str(output_root), save_images=False)
    cfg["device"]["device"] = "cpu"
    return cfg


def main() -> int:
    table = widths()
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for task, template_path in TEMPLATES.items():
            template = yaml.safe_load(template_path.read_text(encoding="utf-8"))
            for model in ("mlp", "rff", "rff_chebyshev", "cafe", "cafe_plus"):
                hidden, depth = table[(task, model)]
                cfg = build_config(template, model, hidden, depth, task, root)
                validate_config(cfg)
                trainer, coords, target = prepare(cfg)
                history = trainer.fit(coords, target)
                summary = json.loads((trainer.output_dir / "summary.json").read_text())
                final = history[-1]
                rows.append(dict(
                    task=task, dimension=TASKS[task][0], model=model,
                    hidden_features=hidden, hidden_layers=depth,
                    params=json.dumps(cfg["model"]["params"], sort_keys=True),
                    trainable_parameters=summary["trainable_parameters"],
                    step=final["step"], mse=shaped(final["mse"], 6),
                    psnr=shaped(final["psnr"], 4), loss=shaped(final["loss"], 6),
                    seconds=shaped(summary["elapsed_time"], 3)))
                psnr = "n/a" if final["psnr"] is None else f"{final['psnr']:.3f}"
                print(f"{task:6s} {model:14s} hidden={hidden:4d} depth={depth} "
                      f"params={summary['trainable_parameters']:7,} "
                      f"mse={final['mse']:.6f} psnr={psnr}")
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {OUT.relative_to(ROOT)} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
