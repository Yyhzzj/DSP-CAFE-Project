"""Check the five baselines through public training, using B's CSV as read-only input."""

import argparse
import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from models import MODEL_PARAM_FIELDS, build_model  # noqa: E402
from train import prepare  # noqa: E402
from training_config import load_config  # noqa: E402

TABLE = HERE.parent / "B_model_tests" / "param_table.csv"
TASKS = {"1D": "signal", "2D": "image"}
MODELS = ("mlp", "rff", "rff_chebyshev", "cafe", "cafe_plus")
ANCHOR = "cafe_plus (upstream CAFE_Net)"
B_KEY = "encoder_rff.B"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read_table():
    with TABLE.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    table = {(row["dimension"], row["model"]): row for row in rows}
    expected = {(dim, name) for dim in TASKS for name in (*MODELS, ANCHOR)}
    require(set(table) == expected and len(rows) == len(table), "Missing, extra or duplicate rows")
    return table


def params(row):
    name = "official_cafe" if row["model"] == ANCHOR else row["model"]
    values = {}
    for key in MODEL_PARAM_FIELDS[name]:
        raw = row[key]
        if key == "hidden_features" and raw == "auto":
            values[key] = 0
        else:
            values[key] = float(raw) if key == "rff_scale" else int(raw)
    return values


def counts(model, row, anchor):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(trainable == int(row["trainable_parameters"]), row)
    require(int(row["anchor_parameters"]) == anchor, row)
    require(round(trainable / anchor, 3) == float(row["ratio"]), row)
    return dict(total_parameters=total, trainable_parameters=trainable)


def compare_step(model, official, x, target):
    """Compare trainable gradients and one independent Adam step on the same device."""
    model.load_state_dict(official.state_dict(), strict=True)
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    frozen = official.encoder_rff.B.detach().clone()
    outputs = []
    for net in (model, official):
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        opt.zero_grad(set_to_none=True)
        pred = net(x) if net is model else net(x.unsqueeze(0)).squeeze(0)
        outputs.append(pred.detach())
        torch.nn.functional.mse_loss(pred, target).backward()
        opt.step()
        require(torch.equal(net.encoder_rff.B, frozen), "RFF changed during parity check")

    def gradients(net):
        return {k: p.grad for k, p in net.named_parameters() if p.requires_grad}

    def exact_error(a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        return (a - b).abs().max().item()

    mine, reference = gradients(model), gradients(official)
    require(mine.keys() == reference.keys() == before.keys(), "Trainable parameter mismatch")
    for g in mine.values():
        require(g is not None and torch.isfinite(g).all(), "Missing or nonfinite gradient")
    require(max_change(model, before) > 0, "No Adam update")
    other = dict(official.named_parameters())
    return dict(output_error=exact_error(*outputs),
                grad_error=max(exact_error(g, reference[k]) for k, g in mine.items()),
                step_error=max(exact_error(p.detach(), other[k].detach())
                               for k, p in model.named_parameters()))


def max_change(model, before):
    return max((p.detach() - before[k]).abs().max().item() for k, p in model.named_parameters())


def check_outputs(trainer, x, y, history, expected_counts, frozen):
    path = trainer.output_dir
    cfg = trainer.config
    require(load_config(path / "config.yaml") == cfg, "Config snapshot")
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    env = json.loads((path / "environment.json").read_text(encoding="utf-8"))
    for key, value in expected_counts.items():
        require(summary[key] == env[key] == value, key)
    require(summary["status"] == "completed" and summary["completed_steps"] == 5, "Step count")
    with (path / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require([int(r["step"]) for r in rows] == [0, 2, 4, 5], "Log steps")
    for row, record in zip(rows, history, strict=True):
        require(row == {k: "" if v is None else str(v) for k, v in record.items()
                        if k != "exact_match"}, "CSV differs from history")
        freq = record["frequency_mse"]
        require(math.isclose(freq, record["mse"], rel_tol=1e-6), "Frequency MSE")
        bands = sum(record[f"{b}_mse_contribution"] for b in ("low", "mid", "high"))
        require(math.isclose(bands, freq, rel_tol=1e-12, abs_tol=1e-12), "Band sum")
    best = (min(history, key=lambda r: r["mse"]) if trainer.task == "signal"
            else max(history, key=lambda r: r["psnr"]))
    require(summary["best"] == best and summary["final"] == history[-1], "Summary mismatch")
    for label, record in (("best", best), ("last", history[-1])):
        ck = torch.load(path / f"{label}_model.pth", weights_only=True, map_location=x.device)
        require(ck["step"] == record["step"] and ck["metrics"] == record, label)
        require(ck["model_config"] == cfg["model"], "Model metadata")
        restored, _, _ = prepare(cfg)
        if frozen is not None:
            # Same seed would otherwise conceal a missing buffer.
            restored.model.encoder_rff.B.zero_()
        restored.model.load_state_dict(ck["model"], strict=True)
        restored.optimizer.load_state_dict(ck["optimizer"])
        restored.scheduler.load_state_dict(ck["scheduler"])
        if frozen is not None:
            require(torch.equal(restored.model.encoder_rff.B, frozen), "RFF restore")
        metrics, pred = restored._measure(x, y)
        require(all(record[k] == v for k, v in metrics.items()), "Reloaded metrics")
        if label == "last":
            with torch.no_grad():
                require(torch.equal(pred, trainer.model(x)), "Final prediction changed")
    return best["step"]


def smoke(row, anchor_row, device, output):
    task = TASKS[row["dimension"]]
    name = row["model"]
    cfg = load_config(ROOT / f"configs/smoke_frequency_{task}.yaml")
    cfg["model"].update(name=name, params=params(row))
    cfg["device"]["device"] = device
    cfg["output"]["root"] = output
    trainer, x, y = prepare(cfg)
    model = trainer.model
    anchor = int(anchor_row["trainable_parameters"])
    size = counts(model, row, anchor)
    require(size["total_parameters"] == size["trainable_parameters"], "Unexpected frozen parameter")
    frozen = None
    if name != "mlp":
        b = dict(model.named_buffers())[B_KEY]
        require(not b.requires_grad and b.shape == (params(row)["rff_mapping_size"], x.size(1)),
                "Invalid frequency matrix")
        require(all(p is not b for g in trainer.optimizer.param_groups for p in g["params"]),
                "Frequency matrix in optimizer")
        frozen = b.clone()

    layers = model.feature_names()
    pred, features = model.forward_with_features(x, layers)
    with torch.no_grad():
        require(pred.shape == y.shape and torch.equal(pred, model(x)), "Feature prediction")
    require(tuple(features) == layers and "backbone" in layers, "Missing layers")
    for key, value in features.items():
        require(value.ndim == 2 and len(value) == len(x) and not value.requires_grad
                and value.device == x.device and value.dtype == x.dtype and torch.isfinite(value).all(), key)

    del pred, features
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    history = trainer.fit(x, y)
    for key, p in model.named_parameters():
        require(p.grad is not None and torch.isfinite(p.grad).all(), key)
        require(trainer.optimizer.state[p]["step"].item() == 5, key)
    delta = max_change(model, before)
    require(math.isfinite(delta) and delta > 0, "No finite update")
    if frozen is not None:
        require(torch.equal(frozen, model.encoder_rff.B), "Frequency matrix changed")
    best = check_outputs(trainer, x, y, history, size, frozen)
    result = dict(task=task, device=device, model=name, **size,
                  frozen_B=0 if frozen is None else frozen.numel(), layers="|".join(layers),
                  steps=history[-1]["step"], max_update=delta, best_step=best,
                  mse=history[-1]["mse"], frequency_mse=history[-1]["frequency_mse"],
                  max_parseval_error=max(r["parseval_error"] for r in history),
                  best_last_reload="PASS")
    if name == "cafe_plus":
        official = build_model("official_cafe", params(anchor_row), x.size(1), y.size(1)).to(device)
        upstream = counts(official, anchor_row, anchor)
        require(upstream["total_parameters"] == anchor + frozen.numel(), "Official B count")
        # A fresh pair keeps the parity step independent of the five smoke updates.
        fresh = build_model(name, params(row), x.size(1), y.size(1)).to(device)
        result.update(official_total=upstream["total_parameters"],
                      **compare_step(fresh, official.network, x, y))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Refresh the full CPU + CUDA CSV")
    args = parser.parse_args()
    table = read_table()
    results = []
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
        print(torch.cuda.get_device_name())
    else:
        print("SKIP CUDA: torch.cuda.is_available() is False")
    for dim in TASKS:
        for device in devices:
            for name in MODELS:
                with tempfile.TemporaryDirectory() as output:
                    row = smoke(table[dim, name], table[dim, ANCHOR], device, output)
                results.append(row)
                print("PASS", dim, device, name, row["trainable_parameters"], flush=True)
    if args.record:
        require("cuda" in devices, "Full record needs CUDA. Existing CSV preserved.")
        fields = list(dict.fromkeys(k for row in results for k in row))
        path = HERE / "model_integration.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
    print(f"PASS: {len(results)} runs on {devices}, torch {torch.__version__}")


if __name__ == "__main__":
    main()
