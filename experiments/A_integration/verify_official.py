"""Check the pinned upstream snapshot on tiny synthetic inputs. No training."""
import ast
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "third_party/CAFE"
PIN = "e4bfb3309f81f7400a6dc18f8e38d464867c9fba"


def git(*args):
    return subprocess.check_output(["git", "-C", str(SRC), *args], text=True).strip()


def expect_error(label, exc, call):
    try:
        call()
    except exc as error:
        print("EXPECTED", label, type(error).__name__, str(error).splitlines()[0])
    else:
        raise AssertionError(f"{label} unexpectedly accepted")


def rectangular_dataset():
    # Execute only upstream data definitions, without optional plotting/progress imports.
    path = SRC / "Demo_full_resolution_fitting.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"get_mgrid", "img2tensor", "ImageFittingDataset"}
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                 and node.name in names]
    assert len(tree.body) == len(names)
    import os
    import scipy.io as sio
    from torch.utils.data import Dataset
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor

    scope = dict(torch=torch, np=np, Image=Image, os=os, sio=sio, Dataset=Dataset,
                 Compose=Compose, Normalize=Normalize, Resize=Resize, ToTensor=ToTensor)
    exec(compile(tree, str(path), "exec"), scope)
    return scope["ImageFittingDataset"]


def check_pixels(coords, pixels, rgb):
    h, w, _ = rgb.shape
    assert coords.dtype == pixels.dtype == torch.float32
    assert coords.shape == (h * w, 2) and pixels.shape == (h * w, 3)
    for k in range(h * w):
        row, col = divmod(k, w)
        expected = torch.tensor([2 * row / (h - 1) - 1, 2 * col / (w - 1) - 1])
        torch.testing.assert_close(coords[k], expected)
        torch.testing.assert_close(pixels[k], torch.tensor(rgb[row, col]) / 127.5 - 1)
    restored = ((pixels / 2 + 0.5).view(h, w, 3) * 255).round().byte().numpy()
    np.testing.assert_array_equal(restored, rgb)
    print("PASS", h, w, "all coordinate/RGB pairs and rounded uint8 round trip",
          "first, next row, last:", coords[[0, w, -1]].tolist())


def check_images(utils, folder):
    path = folder / "fixture.png"
    rgb = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)
    rgb[-1, -1, -1] = 255
    Image.fromarray(rgb).convert("RGBA").save(path)
    raw = utils.img2tensor(str(path), 3, normalize=False)
    assert raw.shape == (3, 3, 3) and raw.dtype == torch.float32
    torch.testing.assert_close(raw, torch.tensor(rgb).permute(2, 0, 1) / 255)
    square = utils.ImageFitting(str(path), 3)
    check_pixels(*square[0], rgb)
    x, y = next(iter(DataLoader(square, batch_size=1)))
    assert x.shape == (1, 9, 2) and y.shape == (1, 9, 3)
    print("PASS RGBA to RGB, CHW, [0,1], normalized [-1,1], batch", x.shape, y.shape)
    rect = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    Image.fromarray(rect).save(path)
    assert utils.img2tensor(str(path), 3).shape == (3, 3, 3)
    print("PASS square loader resized 3x4 to 3x3")
    expect_error("square grid tuple", TypeError, lambda: utils.get_mgrid((3, 4)))
    full = rectangular_dataset()(str(path), 3, 4, sample_points=5)
    check_pixels(full.coords, full.pixels, rect)
    sx, sy = full[0]
    assert len(sx.unique(dim=0)) == 5
    for coord, color in zip(sx, sy):
        torch.testing.assert_close(color, full.pixels[(full.coords == coord).all(1)].squeeze(0))
    print("PASS full-resolution definitions only, sampled pairs", len(sx))
    return full.coords


def check_models(model, utils, demo, grid, device):
    net = model.CAFE_Net().to(device)
    x = grid.unsqueeze(0).to(device)
    features = {}

    def observe(module, inputs, result):
        features["mult_block"] = tuple(result.shape)

    handle = net.mult_block.register_forward_hook(observe)
    try:
        pred = net(x)
    finally:
        handle.remove()
    assert pred.shape == (1, 12, 3) and features["mult_block"] == (1, 12, 236)
    assert pred.device == x.device and pred.dtype == torch.float32
    loss = demo.mse_fn(pred, torch.zeros_like(pred))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in net.parameters() if p.requires_grad)
    count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert count == 224439
    print("PASS", device, "2D forward/backward", pred.shape, features, count)
    expect_error(device + " unbatched", ValueError, lambda: net(x[0]))
    t = utils.get_mgrid(7, dim=1).unsqueeze(0).to(device)
    expect_error(device + " default on 1D", RuntimeError, lambda: net(t))
    mono = model.CAFE_Net(in_features=1, out_features=1).to(device)
    assert mono(t).shape == (1, 7, 1)
    assert model.PE_CAFE_Net().to(device)(x).shape == (1, 12, 3)
    print("PASS", device, "configured 1D [1,7,1], PE variant [1,12,3]")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    assert git("rev-parse", "HEAD") == PIN and not git("status", "--porcelain")
    sys.path.insert(0, str(SRC))
    import model
    import utils
    import Demo_imagefitting as demo

    assert all(Path(m.__file__).resolve().parent == SRC for m in (model, utils, demo))
    print(PIN, sys.version.split()[0], np.__version__, torch.__version__, torchvision.__version__)
    np.random.seed(0)
    torch.manual_seed(0)
    a = np.arange(4, dtype=np.float32)
    t = torch.from_numpy(a)
    torch.testing.assert_close(t, torch.arange(4, dtype=torch.float32))
    np.testing.assert_array_equal(t.numpy(), a)
    np.testing.assert_array_equal(np.asarray(t), a)
    print("PASS NumPy round trip", t.tolist())
    with TemporaryDirectory() as temp:
        grid = check_images(utils, Path(temp))
    ones = torch.ones(3)
    assert demo.mse_fn(ones, -ones).item() == 4
    assert demo.psnr_fn(ones, torch.zeros_like(ones)).item() == 0
    assert torch.isposinf(demo.psnr_fn(ones, ones))
    print("PASS MSE and PSNR unit peak including exact match")
    check_models(model, utils, demo, grid, "cpu")
    if torch.cuda.is_available():
        print("CUDA", torch.version.cuda, torch.cuda.get_device_name(0))
        check_models(model, utils, demo, grid, "cuda")
    else:
        print("SKIP CUDA unavailable")


if __name__ == "__main__":
    main()
