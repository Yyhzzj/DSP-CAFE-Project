"""B: parameter budget table for the five baselines.

Anchors are the pinned upstream default at the repository yaml settings
(rff_mapping_size=88, cheb_order=30, num_branches=3, hidden_layers=1, hidden
width auto), one anchor per task type because the Chebyshev branch scales with
input_dim. Each baseline's hidden width is then chosen so its trainable
parameter count lands closest to that anchor.

    python -B experiments/B_model_tests/build_param_table.py
"""

import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models import MODEL_PARAM_FIELDS, build_model  # noqa: E402
from models.cafe import CAFEPlusNet  # noqa: E402

BASELINES = ("mlp", "rff", "rff_chebyshev", "cafe", "cafe_plus")
# The committed smoke yamls: signal is (1 -> 1), image is (2 -> 3).
OUTPUT_DIM = {1: 1, 2: 3}
SHARED = dict(rff_mapping_size=88, rff_scale=30.0, cheb_order=30, num_branches=3)
OUT = Path(__file__).resolve().parent / "param_table.csv"


def trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build(name: str, dim: int, hidden: int, depth: int = 1):
    """dim is the input width; the task fixes the output width used by the yamls."""
    overrides = {key: SHARED[key] for key in MODEL_PARAM_FIELDS[name] if key in SHARED}
    overrides.update(hidden_features=hidden, hidden_layers=depth)
    return build_model(name, overrides, dim, OUTPUT_DIM[dim])


def anchors() -> dict[int, int]:
    return {dim: trainable(CAFEPlusNet(dim, OUTPUT_DIM[dim], hidden_features=0,
                                      hidden_layers=1, **SHARED)) for dim in (1, 2)}


def best_width(name: str, dim: int, anchor: int, depth: int) -> tuple[int, int]:
    best = None
    for hidden in range(8, 2001, 2):
        count = trainable(build(name, dim, hidden, depth))
        distance = abs(count - anchor)
        if best is None or distance < best[0]:
            best = (distance, hidden, count)
    return best[1], best[2]


def main() -> int:
    target = anchors()
    rows = []
    print(f"anchor 1D={target[1]:,}  2D={target[2]:,}\n")
    for dim in (2, 1):
        anchor = target[dim]
        rows.append(dict(dimension=f"{dim}D", model="cafe_plus (upstream CAFE_Net)",
                         hidden_layers=1, hidden_features="auto", **SHARED,
                         trainable_parameters=anchor, anchor_parameters=anchor, ratio=1.0))
        for name in BASELINES:
            # A depth-1 MLP cannot approach the anchor at any width: 2H + out*H only.
            depth = 4 if name == "mlp" else 1
            hidden, count = best_width(name, dim, anchor, depth)
            model = build(name, dim, hidden, depth)
            overrides = {k: SHARED[k] for k in MODEL_PARAM_FIELDS[name] if k in SHARED}
            row = dict(dimension=f"{dim}D", model=name, hidden_layers=depth,
                       **{k: overrides.get(k, "-") for k in SHARED},
                       hidden_features=hidden, trainable_parameters=count,
                       anchor_parameters=anchor, ratio=round(count / anchor, 3))
            rows.append(row)
            del model

    fields = ["dimension", "model", "hidden_layers", "hidden_features", "rff_mapping_size",
              "rff_scale", "cheb_order", "num_branches", "trainable_parameters",
              "anchor_parameters", "ratio"]
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'dim':4s} {'model':28s} {'depth':>5s} {'width':>6s} {'params':>10s} {'ratio':>6s}")
    for row in rows:
        print(f"{row['dimension']:4s} {row['model']:28s} {row['hidden_layers']:5d} "
              f"{str(row['hidden_features']):>6s} {row['trainable_parameters']:10,} "
              f"{row['ratio']:6.3f}")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
