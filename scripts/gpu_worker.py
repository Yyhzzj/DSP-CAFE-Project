"""One isolated public train.prepare / Trainer.fit invocation for run_gpu_jobs."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

from train import prepare
from scripts.check_data import require


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    os.replace(temp, path)


def initial_hash(model):
    """Hash named state, including persistent buffers, independent of device and pickle."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode()
        digest.update(header + b"\n")
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def run(path):
    request = json.loads((path / "request.json").read_text(encoding="utf-8"))
    cfg = request["config"]
    if cfg["experiment"]["kind"] == "formal":
        require(path.resolve() == Path(cfg["output"]["root"]).resolve(), "Wrong worker path")
        trainer, coords, target = prepare(cfg, formal_job=request["job_id"])
    else:
        trainer, coords, target = prepare(cfg)
    actual = initial_hash(trainer.model)
    receipt = {"initial_state_sha256": actual}
    write_json(path / "receipt.json", receipt)
    require(not request["expected"] or actual == request["expected"],
            "Initial model state SHA256 mismatch")
    try:
        trainer.fit(coords, target)
    finally:
        if trainer.output_dir is not None:
            receipt["run_id"] = trainer.output_dir.name
            write_json(path / "receipt.json", receipt)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
