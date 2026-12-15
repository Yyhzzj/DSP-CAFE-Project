"""Unit tests for the public data boundary. No upstream checkout or downloads needed."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from datasets import (
    flatten_image,
    load_image,
    make_1d_coordinates,
    make_2d_grid,
    restore_image,
)


def position_rgb(row: int, col: int) -> tuple[int, int, int]:
    return 100 * row, 80 * col, 255 - (4 * row + col)


class GridTests(unittest.TestCase):
    def test_all_grid_points(self):
        for h, w in [(3, 3), (3, 4), (4, 3), (1, 4), (3, 1), (1, 1)]:
            with self.subTest(shape=(h, w)):
                grid = make_2d_grid((h, w))
                self.assertEqual(grid.shape, (h * w, 2))
                self.assertEqual(grid.dtype, torch.float32)
                self.assertEqual(grid.device.type, "cpu")
                self.assertTrue((grid.abs() <= 1).all())
                self.assertEqual(grid[0].tolist(), [-1, -1])
                self.assertEqual(grid[-1].tolist(), [1 if h > 1 else -1, 1 if w > 1 else -1])
                for row in range(h):
                    for col in range(w):
                        y = 2 * row / (h - 1) - 1 if h > 1 else -1.0
                        x = 2 * col / (w - 1) - 1 if w > 1 else -1.0
                        torch.testing.assert_close(grid[row * w + col], torch.tensor([y, x]))

    def test_invalid_sizes(self):
        for shape in [(), (2,), (1, 2, 3), (0, 2), (3, -1), (True, 4), (2, 3.0), 5]:
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    make_2d_grid(shape)
                with self.assertRaises(ValueError):
                    restore_image(torch.zeros(6, 3), shape)
                with self.assertRaises(ValueError):
                    load_image("unused.png", size=shape)

    def test_invalid_layouts(self):
        for shape in [(3, 4), (1, 3, 4, 5), (0, 3, 4), (3, 0, 4), (3, 4, 0)]:
            with self.assertRaises(ValueError):
                flatten_image(torch.empty(shape))
        for shape in [(11, 3), (13, 3), (12, 0), (12,), (1, 12, 3)]:
            with self.assertRaises(ValueError):
                restore_image(torch.empty(shape), (3, 4))
        with self.assertRaises(TypeError):
            flatten_image(None)
        with self.assertRaises(TypeError):
            restore_image([], (1, 1))

    def test_noncontiguous_and_gradients(self):
        image = torch.arange(24, dtype=torch.float64).reshape(2, 4, 3).transpose(1, 2)
        image.requires_grad_()
        self.assertFalse(image.is_contiguous())
        pixels, shape = flatten_image(image)
        self.assertEqual(shape, (3, 4))
        torch.testing.assert_close(restore_image(pixels, shape), image, rtol=0, atol=0)
        # Use a separate strided view to exercise restoration of non-contiguous predictions.
        strided = torch.stack((pixels, -pixels), dim=-1)[..., 0]
        self.assertFalse(strided.is_contiguous())
        output = restore_image(strided, shape)
        torch.testing.assert_close(output, image, rtol=0, atol=0)
        output.square().sum().backward()
        torch.testing.assert_close(image.grad, 2 * image)

    def test_single_pixel_single_channel(self):
        image = torch.tensor([[[42]]], dtype=torch.uint8)
        pixels, shape = flatten_image(image)
        self.assertEqual(pixels.shape, (1, 1))
        torch.testing.assert_close(restore_image(pixels, shape), image)


class ImageTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "small.png"
        source = Image.new("RGB", (4, 3))
        source.putdata([position_rgb(r, c) for r in range(3) for c in range(4)])
        source.save(self.path)

    def test_each_rgb_pixel_and_coordinate(self):
        image, size = load_image(self.path)
        self.assertEqual(size, (3, 4))
        self.assertEqual(image.shape, (3, 3, 4))
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(image.device.type, "cpu")
        self.assertEqual((image.min().item(), image.max().item()), (-1, 1))
        pixels, grid_shape = flatten_image(image)
        self.assertEqual(grid_shape, size)
        self.assertEqual(pixels.shape, (12, 3))
        coords = make_2d_grid(grid_shape)
        for k in range(12):
            row, col = divmod(k, 4)
            expected = torch.tensor(position_rgb(row, col)) / 255 * 2 - 1
            torch.testing.assert_close(coords[k], torch.tensor([row - 1, 2 * col / 3 - 1]))
            torch.testing.assert_close(pixels[k], expected, rtol=0, atol=0)
        torch.testing.assert_close(restore_image(pixels, grid_shape), image, rtol=0, atol=0)

    def test_rgba_and_grayscale(self):
        for mode, value, rgb in [("RGBA", (12, 255, 0, 0), [12, 255, 0]), ("L", 61, [61] * 3)]:
            with self.subTest(mode=mode):
                Image.new(mode, (2, 3), value).save(self.path)
                image, shape = load_image(str(self.path), normalize=False)
                self.assertEqual(shape, (3, 2))
                self.assertEqual(image.shape, (3, 3, 2))
                self.assertEqual(image.dtype, torch.float32)
                expected = torch.tensor(rgb).view(3, 1, 1) / 255
                torch.testing.assert_close(image, expected.expand_as(image))

    def test_explicit_resize(self):
        image, shape = load_image(self.path, size=[4, 2], normalize=False)
        self.assertEqual(shape, (4, 2))
        self.assertEqual(image.shape, (3, 4, 2))
        with Image.open(self.path) as source:
            resized = source.resize((2, 4), Image.Resampling.BILINEAR)
            for row in range(4):
                for col in range(2):
                    expected = torch.tensor(resized.getpixel((col, row))) / 255
                    torch.testing.assert_close(image[:, row, col], expected)

    def test_file_errors(self):
        with self.assertRaises(FileNotFoundError):
            load_image(self.path.with_suffix(".jpg"))
        with self.assertRaises(ValueError):
            load_image(self.path.with_suffix(".MAT"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable in this PyTorch runtime")
    def test_cuda_matches_cpu(self):
        device = torch.device("cuda", torch.cuda.current_device())
        cpu, shape = load_image(self.path)
        gpu, gpu_shape = load_image(self.path, device=device)
        self.assertEqual(shape, gpu_shape)
        self.assertEqual(gpu.device, device)
        torch.testing.assert_close(gpu.cpu(), cpu)
        pixels, size = flatten_image(gpu)
        self.assertEqual(pixels.device, device)
        torch.testing.assert_close(restore_image(pixels, size), gpu, rtol=0, atol=0)
        for dims in [shape, (4, 3), (1, 1)]:
            grid = make_2d_grid(dims, device="cuda")
            self.assertEqual(grid.device, device)
            torch.testing.assert_close(grid.cpu(), make_2d_grid(dims))
        coords, times = make_1d_coordinates(100, 44100, device=device)
        for actual, expected in zip((coords, times), make_1d_coordinates(100, 44100)):
            self.assertEqual(actual.device, device)
            torch.testing.assert_close(actual.cpu(), expected)


class TimeTests(unittest.TestCase):
    def test_model_and_physical_axes(self):
        for n in (1, 2, 100):
            with self.subTest(n=n):
                coords, time = make_1d_coordinates(n, 80.5, t0_s=-0.125)
                for values in (coords, time):
                    self.assertEqual(values.shape, (n, 1))
                    self.assertEqual(values.device.type, "cpu")
                self.assertEqual(coords.dtype, torch.float32)
                self.assertEqual(time.dtype, torch.float64)
                self.assertEqual(coords[0].item(), -1)
                self.assertEqual(coords[-1].item(), 1 if n > 1 else -1)
                self.assertEqual(time[0].item(), -0.125)
                self.assertFalse(torch.equal(coords, time))
                for i in range(n):
                    self.assertAlmostEqual(time[i].item(), -0.125 + i / 80.5, places=14)
                    self.assertAlmostEqual(coords[i].item(), 2 * i / max(1, n - 1) - 1, places=6)
                if n > 1:
                    dt = time.diff(dim=0)
                    torch.testing.assert_close(dt, torch.full_like(dt, 1 / 80.5), atol=1e-14, rtol=0)

    def test_rate_changes_only_time(self):
        x, t = make_1d_coordinates(100, 100)
        y, s = make_1d_coordinates(100, 200)
        self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(t, 2 * s))
        self.assertEqual(t[0].item(), 0.0)
        self.assertAlmostEqual(t[-1].item(), 0.99)

    def test_invalid_sample_parameters(self):
        for n in (0, -1, 2.5, True, "3"):
            with self.assertRaises(ValueError):
                make_1d_coordinates(n, 10)
        for value in (float("nan"), float("inf"), -float("inf"), False, "5", None):
            with self.assertRaises(ValueError):
                make_1d_coordinates(3, value)
            with self.assertRaises(ValueError):
                make_1d_coordinates(3, 10, t0_s=value)
        for rate in (0, -1.5):
            with self.assertRaises(ValueError):
                make_1d_coordinates(3, rate)


if __name__ == "__main__":
    unittest.main()
