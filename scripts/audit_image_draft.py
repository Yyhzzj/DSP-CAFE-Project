"""Read-only candidate audit. No formal authorization or training."""
import argparse
import csv
import hashlib
from pathlib import Path

import yaml
from PIL import Image

from losses import validate_loss
from models import build_model
from scripts.gpu_worker import initial_hash
from training_config import seed_everything


def require(ok, label):
    if not ok:
        raise ValueError(label)


def audit(folder):
    with (folder / "manifest.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with Path("experiments/B_model_tests/param_table.csv").open(encoding="utf-8-sig") as f:
        table = {r["model"]: r for r in csv.DictReader(f)
                 if r["dimension"] == "2D" and r["hidden_features"] != "auto"}
    images, groups, states = {}, {}, {}
    ids = {r["job_id"] for r in rows}
    require(len(rows) == len(ids) == 126, "job count or duplicate ID")
    require(ids == {p.stem for p in folder.glob("f2v1_*.yaml")}, "unlisted YAML")
    for row in rows:
        job = row["job_id"]
        model, loss = row["model"], row["loss"]
        size, seed = int(row["resolution"]), int(row["seed"])
        image = row["image"]
        suffix = "" if loss == "mse" else "_" + loss
        require(job == f"f2v1_{model}_{image}_{size}_s{seed}{suffix}", job)
        require(row["config"] == f"configs/formal_2d_v1/{job}.yaml", job)
        c = yaml.safe_load((folder / (job + ".yaml")).read_text(encoding="utf8"))
        e, m, d = c["experiment"], c["model"], c["data"]
        require(e["kind"] == "formal" and e["task_type"] == "image"
                and seed == e["seed"] and seed in (42, 43, 44), job)
        require(size in (256, 512) and d["grid_shape"] == [size, size]
                and d["normalize"] is True and c["device"]["device"] == "cuda", job)
        require(d["data_id"] == row["data_id"] == "formal_" + image, job)
        path = Path(d["data_path"])
        require(path.resolve().parent == Path("third_party/CAFE/data").resolve(), job)
        if image not in images:
            with Image.open(path) as im:
                im.load()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                print(image, path, im.size, im.mode, path.stat().st_size, digest)
                images[image] = path
        require(images[image] == path, job)
        require((m["name"], m["input_dim"], m["output_dim"]) == (model, 2, 3), job)
        spec = table[model]
        params = {k: float(spec[k]) for k in ("hidden_layers", "hidden_features",
                  "rff_mapping_size", "rff_scale", "cheb_order", "num_branches")
                  if spec[k] != "-"}
        require(m["params"] == params and c["loss"]["name"] == loss, job)
        validate_loss(**c["loss"], task_type="image", data=d, evaluation=c["evaluation"])
        seed_everything(seed)
        net = build_model(model, m["params"], 2, 3)
        count = sum(p.numel() for p in net.parameters() if p.requires_grad)
        require(count == int(spec["trainable_parameters"]), job)
        state = initial_hash(net)
        require(states.setdefault((model, seed), state) == state, job)
        group = groups.setdefault((image, size, seed), {})
        if model == "cafe_plus":
            c.pop("loss")
            require(group.setdefault("paired", c) == c, job)
        group[model, loss] = state
        print(job, count, state)
    require(len(images) == len(set(images.values())) == 3 and len(groups) == 18, "grid")
    expected = {(m, "mse") for m in table} | {("cafe_plus", "fft"),
                                              ("cafe_plus", "fft_weighted")}
    for key, group in groups.items():
        group.pop("paired")
        require(set(group) == expected, key)
    print("PASS 126 jobs, 18 groups, 15 initial states")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
