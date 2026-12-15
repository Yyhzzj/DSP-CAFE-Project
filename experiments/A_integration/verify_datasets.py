"""Compare public dataset utilities against the pinned CAFE data definitions."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

# Keep imports local even with python -I. Reuse the stage-two upstream extractor.
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
from datasets import flatten_image, load_image, make_1d_coordinates, make_2d_grid, restore_image
from verify_official import PIN, SRC, git, rectangular_dataset


def check_time() -> None:
    coords, seconds = make_1d_coordinates(9, 8, t0_s=0.25)
    expected = torch.tensor([[0.25 + i / 8] for i in range(9)], dtype=torch.float64)
    torch.testing.assert_close(seconds, expected, rtol=0, atol=0)
    assert coords[0].item() == -1 and coords[-1].item() == 1
    print("PASS 1D n=9 fs=8 Hz, t=0.25..1.25 s, dt=0.125 s, model=-1..1")


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run without -O")
    if git("rev-parse", "HEAD") != PIN or git("status", "--porcelain"):
        raise RuntimeError("Expected clean upstream CAFE at " + PIN)
    sys.path.insert(0, str(SRC))
    import utils

    assert Path(utils.__file__).resolve() == SRC / "utils.py"
    full_image = rectangular_dataset()
    print("CAFE", PIN, "torch", torch.__version__, "device=cpu")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "positions.png"
        for h, w in [(3, 3), (3, 4), (4, 3)]:
            source = Image.new("RGB", (w, h))
            source.putdata([(60 * r, 70 * c, 255 - (r * w + c))
                            for r in range(h) for c in range(w)])
            source.save(path)
            if h == w:
                reference = utils.ImageFitting(str(path), h)
                entry = "utils.ImageFitting"
            else:
                # Compare ordered full tables, before __getitem__ randomly samples them.
                reference = full_image(str(path), h, w)
                entry = "full-resolution data definitions"
            image, actual = load_image(path)
            grid = make_2d_grid(actual)
            pixels, shape = flatten_image(image)
            assert actual == shape == (h, w)
            torch.testing.assert_close(grid, reference.coords, atol=0, rtol=0)
            torch.testing.assert_close(pixels, reference.pixels, atol=0, rtol=0)
            torch.testing.assert_close(restore_image(pixels, shape), image, atol=0, rtol=0)
            print(f"PASS {h}x{w} {entry}: {h*w} coordinates and RGB rows exact, CHW restored exactly")

        # The last source is 4x3. Compare an explicit square resize with the regular demo.
        resized, shape = load_image(path, size=(3, 3))
        assert shape == (3, 3)
        torch.testing.assert_close(resized, utils.img2tensor(str(path), 3), atol=0, rtol=0)
        print("PASS 4x3 -> 3x3 resize matches utils.img2tensor exactly")
    check_time()


if __name__ == "__main__":
    main()
